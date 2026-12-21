# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Live Hugging Face foundation-model presets for sciml-precision-audit."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from ._constants import AVAILABLE_PRESETS
from ._presets_report import (
    Esm2PresetResult,
    Esm2RegimeMetrics,
    ProteinSpec,
    compute_contact_top_l_jaccard,
    compute_contacts_from_attentions,
    render_esm2_preset_report,
)
from .guard import (
    QuantizedLinear,
    quantize_linear_module,
    replace_submodule,
    selective_fp32_guard,
    validate_quantization_mode,
)
from .invariants import ranking_fidelity_audit

ESM2_8M_MODEL_ID = "facebook/esm2_t6_8M_UR50D"
# Kept in fp32 by run_esm2_8m_preset and printed by format_esm2_preset_report.
ESM2_FP32_GUARD_PREFIXES: Tuple[str, ...] = ("lm_head", "esm.contact_head")

ESM2_CANONICAL_PANEL: Tuple[ProteinSpec, ...] = (
    ProteinSpec(
        name="Human_Ubiquitin",
        uniprot_acc="P0CG48",
        uniprot_range="1-76",
        sequence=(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        ),
        mutations=(
            (44, "I", "A", "conserved_hydrophobic_patch"),
            (8, "L", "P", "conserved_core_strand"),
            (70, "V", "D", "conserved_hydrophobic_core"),
            (48, "K", "R", "conservative_surface"),
        ),
    ),
    ProteinSpec(
        name="Human_Insulin_B",
        uniprot_acc="P01308",
        uniprot_range="25-54",
        sequence="FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
        mutations=(
            (7, "C", "S", "conserved_disulfide_B7"),
            (19, "C", "S", "conserved_disulfide_B19"),
            (23, "G", "V", "conserved_turn_B23"),
            (29, "K", "R", "conservative_c_terminal"),
        ),
    ),
)


def _import_transformers() -> Tuple[Any, Any]:
    """Lazily import Hugging Face transformers classes needed for the ESM-2 preset."""
    try:
        from transformers import AutoTokenizer, EsmForMaskedLM
    except ImportError as exc:
        raise ImportError(
            "The esm2-8m preset requires the optional Hugging Face dependency. "
            'Install it with: pip install "sciml-precision-audit[hf]"'
        ) from exc
    return AutoTokenizer, EsmForMaskedLM


def _evaluate_esm2_panel(
    model: nn.Module,
    tokenizer: Any,
    panel: Sequence[ProteinSpec],
    device: str,
) -> Tuple[float, List[float], Dict[str, torch.Tensor]]:
    """Evaluate masked PPPL, missense delta_log_p scores, and contact maps."""
    mask_id = int(tokenizer.mask_token_id)
    wt_logps: List[float] = []
    delta_logps: List[float] = []
    contacts_by_protein: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for spec in panel:
            enc = tokenizer(spec.sequence, return_tensors="pt")
            input_ids = enc["input_ids"].to(device=device)
            attn_mask = enc["attention_mask"].to(device=device)

            out_wt = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_attentions=True,
            )
            contacts_by_protein[spec.name] = compute_contacts_from_attentions(
                model,
                input_ids,
                out_wt.attentions,
            )[0]

            n_mut = len(spec.mutations)
            batch_ids = input_ids.repeat(n_mut, 1)
            batch_mask = attn_mask.repeat(n_mut, 1)
            for row_idx, (pos, wt_aa, _mut_aa, _role) in enumerate(spec.mutations):
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                if not (int(batch_ids[row_idx, pos].item()) == wt_id):
                    raise ValueError(
                        f"Tokenizer alignment mismatch in {spec.name} at position {pos}."
                    )
                batch_ids[row_idx, pos] = mask_id

            out_masked = model(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                output_attentions=False,
            )
            logits_m = out_masked.logits.detach().cpu().float()

            for row_idx, (pos, wt_aa, mut_aa, _role) in enumerate(spec.mutations):
                log_probs = torch.log_softmax(logits_m[row_idx, pos], dim=-1)
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                mut_id = int(tokenizer.convert_tokens_to_ids(mut_aa))
                wt_lp = float(log_probs[wt_id].item())
                mut_lp = float(log_probs[mut_id].item())
                wt_logps.append(wt_lp)
                delta_logps.append(mut_lp - wt_lp)

    masked_pppl = math.exp(-sum(wt_logps) / len(wt_logps))
    return masked_pppl, delta_logps, contacts_by_protein


def _count_linear_layers(model: nn.Module) -> Tuple[int, int]:
    """Return (quantized_linear_count, total_linear_count)."""
    quant_count = sum(1 for m in model.modules() if isinstance(m, QuantizedLinear))
    fp32_count = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    return quant_count, quant_count + fp32_count


def run_esm2_8m_preset(
    device: str = "cpu",
    mode: str = "dynamic",
) -> Esm2PresetResult:
    """Run the live ESM-2 8M Hugging Face precision audit on two canonical human proteins.

    Evaluates the sequences in ESM2_CANONICAL_PANEL across their curated missense
    mutations under four regimes:
    - ``fp32`` baseline
    - ``int8_dynamic`` (or ``int8_weight_only`` when ``mode="weight_only"``)
    - ``only contact_head`` (only ``esm.contact_head.regression`` quantized)
    - ``selective_fp32_guard`` keeping ``ESM2_FP32_GUARD_PREFIXES`` in fp32
    """
    validate_quantization_mode(mode)
    AutoTokenizer, EsmForMaskedLM = _import_transformers()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(ESM2_8M_MODEL_ID)
    base_model = EsmForMaskedLM.from_pretrained(
        ESM2_8M_MODEL_ID,
        attn_implementation="eager",
    )
    base_model = base_model.to(device=device, dtype=torch.float32).eval()

    model_fp32 = copy.deepcopy(base_model).to(device=device).eval()
    model_all_int8 = (
        selective_fp32_guard(base_model, keep_fp32_prefixes=(), mode=mode)
        .to(device=device)
        .eval()
    )

    model_contact_only = copy.deepcopy(base_model)
    replace_submodule(
        model_contact_only,
        "esm.contact_head.regression",
        quantize_linear_module(model_contact_only.esm.contact_head.regression, mode=mode),
    )
    model_contact_only = model_contact_only.to(device=device).eval()

    model_guarded = (
        selective_fp32_guard(
            base_model,
            keep_fp32_prefixes=ESM2_FP32_GUARD_PREFIXES,
            mode=mode,
        )
        .to(device=device)
        .eval()
    )

    all_int8_label = f"int8_{mode}"
    candidates: List[Tuple[str, nn.Module]] = [
        ("fp32", model_fp32),
        (all_int8_label, model_all_int8),
        ("only contact_head", model_contact_only),
        ("selective_fp32_guard", model_guarded),
    ]

    ref_pppl, ref_delta_logps, ref_contacts = _evaluate_esm2_panel(
        model_fp32,
        tokenizer,
        ESM2_CANONICAL_PANEL,
        device=device,
    )

    regime_metrics: List[Esm2RegimeMetrics] = []
    for label, candidate in candidates:
        if label == "fp32":
            pppl, delta_logps, contacts = ref_pppl, ref_delta_logps, ref_contacts
        else:
            pppl, delta_logps, contacts = _evaluate_esm2_panel(
                candidate,
                tokenizer,
                ESM2_CANONICAL_PANEL,
                device=device,
            )

        pppl_rel_drift = abs(pppl - ref_pppl) / max(ref_pppl, 1e-12)
        ranking = ranking_fidelity_audit(
            ref_scores=ref_delta_logps,
            cand_scores=delta_logps,
            lower_is_better=True,
        )
        mean_jaccard, per_protein_jaccard = compute_contact_top_l_jaccard(
            cand_contacts=contacts,
            ref_contacts=ref_contacts,
            min_sep=24,
        )
        quant_layers, total_layers = _count_linear_layers(candidate)
        regime_metrics.append(
            Esm2RegimeMetrics(
                regime=label,
                quantized_linear_layers=quant_layers,
                total_linear_layers=total_layers,
                masked_pppl=pppl,
                pppl_rel_drift=pppl_rel_drift,
                mutation_ranking=ranking,
                contact_top_l_jaccard_mean=mean_jaccard,
                contact_top_l_jaccard_by_protein=per_protein_jaccard,
            )
        )

    elapsed = time.perf_counter() - t0
    return Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device=device,
        mode=mode,
        n_proteins=len(ESM2_CANONICAL_PANEL),
        n_residues=sum(len(spec.sequence) for spec in ESM2_CANONICAL_PANEL),
        n_mutations=sum(len(spec.mutations) for spec in ESM2_CANONICAL_PANEL),
        elapsed_seconds=elapsed,
        regimes=regime_metrics,
    )


def format_esm2_preset_report(result: Esm2PresetResult) -> str:
    """Format an Esm2PresetResult into an aligned plain-text audit table."""
    return render_esm2_preset_report(
        result=result,
        panel=ESM2_CANONICAL_PANEL,
        guard_prefixes=ESM2_FP32_GUARD_PREFIXES,
    )


__all__ = [
    "AVAILABLE_PRESETS",
    "ESM2_8M_MODEL_ID",
    "ESM2_CANONICAL_PANEL",
    "ESM2_FP32_GUARD_PREFIXES",
    "Esm2PresetResult",
    "Esm2RegimeMetrics",
    "ProteinSpec",
    "compute_contact_top_l_jaccard",
    "compute_contacts_from_attentions",
    "format_esm2_preset_report",
    "run_esm2_8m_preset",
]
