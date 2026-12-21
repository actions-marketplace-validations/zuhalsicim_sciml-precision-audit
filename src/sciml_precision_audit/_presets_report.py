# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Data structures, contact-map scoring, and text formatting for foundation-model presets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn

from .invariants import RankingFidelityReport


@dataclass(frozen=True)
class ProteinSpec:
    """Canonical UniProt sequence and curated single-point missense mutations."""

    name: str
    uniprot_acc: str
    uniprot_range: str
    sequence: str
    mutations: Tuple[Tuple[int, str, str, str], ...]


@dataclass(frozen=True)
class Esm2RegimeMetrics:
    """Precision audit metrics for one quantization regime on the ESM-2 panel."""

    regime: str
    quantized_linear_layers: int
    total_linear_layers: int
    masked_pppl: float
    pppl_rel_drift: float
    mutation_ranking: RankingFidelityReport
    contact_top_l_jaccard_mean: float
    contact_top_l_jaccard_by_protein: Dict[str, float]


@dataclass(frozen=True)
class Esm2PresetResult:
    """Structured results returned by run_esm2_8m_preset."""

    model_id: str
    device: str
    mode: str
    n_proteins: int
    n_residues: int
    n_mutations: int
    elapsed_seconds: float
    regimes: List[Esm2RegimeMetrics]


def _symmetrize(tensor: torch.Tensor) -> torch.Tensor:
    """Symmetrize an attention tensor over its last two sequence axes."""
    return tensor + tensor.transpose(-1, -2)


def _average_product_correct(tensor: torch.Tensor) -> torch.Tensor:
    """Apply Average Product Correction (APC) over the last two sequence axes."""
    row_sum = tensor.sum(dim=-1, keepdim=True)
    col_sum = tensor.sum(dim=-2, keepdim=True)
    total_sum = tensor.sum(dim=(-1, -2), keepdim=True).clamp(min=1e-12)
    return tensor - (row_sum * col_sum) / total_sum


def compute_contacts_from_attentions(
    model: nn.Module,
    input_ids: torch.Tensor,
    attentions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute ESM-2 residue contact probabilities from forward attention maps.

    Works identically whether ``esm.contact_head.regression`` is an ``nn.Linear``
    or a ``QuantizedLinear`` replacement.
    """
    contact_head = model.esm.contact_head
    stacked = torch.stack(list(attentions), dim=1)
    eos_mask = input_ids.ne(contact_head.eos_idx).to(dtype=stacked.dtype)
    eos_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
    stacked = stacked * eos_mask[:, None, None, :, :]
    stacked = stacked[..., :-1, :-1]
    stacked = stacked[..., 1:, 1:]

    batch_size, n_layers, n_heads, seq_len, _ = stacked.size()
    feats = stacked.reshape(batch_size, n_layers * n_heads, seq_len, seq_len)
    feats = _average_product_correct(_symmetrize(feats))
    feats = feats.permute(0, 2, 3, 1).to(dtype=torch.float32)

    logits = contact_head.regression(feats).squeeze(3)
    probs = contact_head.activation(logits)
    return probs.detach().cpu().float()


def compute_contact_top_l_jaccard(
    cand_contacts: Mapping[str, torch.Tensor],
    ref_contacts: Mapping[str, torch.Tensor],
    min_sep: int = 24,
) -> Tuple[float, Dict[str, float]]:
    """Compute Top-L long-range contact Jaccard overlap against the fp32 reference.

    Uses ``sep = min(min_sep, L // 2)`` per protein so sequences with ``L >= 48``
    use the standard CASP long-range separation ``|i - j| >= 24`` while compact
    chains retain a non-degenerate set of upper-triangular pairs.
    """
    per_protein: Dict[str, float] = {}
    for name, ref_mat in ref_contacts.items():
        cand_mat = cand_contacts[name]
        seq_len = int(ref_mat.shape[0])
        sep = min(min_sep, max(1, seq_len // 2))
        iu, ju = torch.triu_indices(seq_len, seq_len, offset=sep)
        ref_vals = ref_mat[iu, ju]
        cand_vals = cand_mat[iu, ju]
        k = min(seq_len, int(ref_vals.numel()))
        top_ref = set(torch.argsort(ref_vals, descending=True)[:k].tolist())
        top_cand = set(torch.argsort(cand_vals, descending=True)[:k].tolist())
        union_size = len(top_ref | top_cand)
        per_protein[name] = 1.0 if union_size == 0 else len(top_ref & top_cand) / union_size

    mean_jaccard = sum(per_protein.values()) / max(len(per_protein), 1)
    return mean_jaccard, per_protein


def _linear_layer_noun(count: int) -> str:
    return "linear layer" if count == 1 else "linear layers"


def _find_full_int8_regime(result: Esm2PresetResult) -> Esm2RegimeMetrics | None:
    expected_label = f"int8_{result.mode}"
    exact = next((r for r in result.regimes if r.regime == expected_label), None)
    if exact is not None:
        return exact
    return next((r for r in result.regimes if r.regime.startswith("int8_")), None)


def render_esm2_preset_report(
    result: Esm2PresetResult,
    panel: Sequence[ProteinSpec],
    guard_prefixes: Sequence[str],
) -> str:
    """Render an Esm2PresetResult into an aligned plain-text audit table."""
    lines: List[str] = []
    prefix_list = list(guard_prefixes)
    lines.append(f"sciml-precision-audit preset: esm2-8m ({result.model_id})")
    ubiquitin, insulin = panel[0], panel[1]
    lines.append(
        "Panel: "
        f"Human Ubiquitin ({len(ubiquitin.sequence)} aa, {ubiquitin.uniprot_acc} {ubiquitin.uniprot_range}) + "
        f"Human Insulin B-chain ({len(insulin.sequence)} aa, "
        f"{insulin.uniprot_acc} {insulin.uniprot_range}), "
        f"{result.n_residues} residues, {result.n_mutations} curated missense mutations"
    )
    lines.append(
        f"Device: {result.device} | Quantization mode: {result.mode} | "
        f"Guard prefixes: {prefix_list!r}"
    )
    lines.append("")
    lines.append(
        f"{'Regime':<22} {'Quant':>7} {'PPPL':>8} {'PPPL Drift':>11} "
        f"{'Mut Tau-b':>10} {'Inv':>6} {'Ubi LR Jacc':>12} {'Mean Top-L Jacc':>16}"
    )
    lines.append("-" * 100)

    for item in result.regimes:
        quant_str = f"{item.quantized_linear_layers}/{item.total_linear_layers}"
        inv_str = f"{item.mutation_ranking.pairwise_inversions}/{item.mutation_ranking.total_pairs}"
        ubi_jacc = item.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            item.contact_top_l_jaccard_mean,
        )
        lines.append(
            f"{item.regime:<22} {quant_str:>7} {item.masked_pppl:>8.4f} "
            f"{item.pppl_rel_drift:>11.2%} {item.mutation_ranking.kendall_tau_b:>10.4f} "
            f"{inv_str:>6} {ubi_jacc:>12.4f} {item.contact_top_l_jaccard_mean:>16.4f}"
        )

    fp32_ref = next((r for r in result.regimes if r.regime == "fp32"), None)
    contact_only = next((r for r in result.regimes if r.regime == "only contact_head"), None)
    all_int8 = _find_full_int8_regime(result)
    guarded = next((r for r in result.regimes if r.regime == "selective_fp32_guard"), None)
    lines.append("")
    if contact_only is not None:
        ubi_only = contact_only.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            contact_only.contact_top_l_jaccard_mean,
        )
        contact_layer_noun = _linear_layer_noun(contact_only.quantized_linear_layers)
        if fp32_ref is None:
            contact_jacc_clause = f"is {ubi_only:.4f}"
        else:
            ubi_fp32 = fp32_ref.contact_top_l_jaccard_by_protein.get(
                "Human_Ubiquitin",
                fp32_ref.contact_top_l_jaccard_mean,
            )
            if math.isclose(ubi_only, ubi_fp32, rel_tol=0.0, abs_tol=1e-12):
                contact_jacc_clause = f"stays at {ubi_only:.4f}"
            elif ubi_only < ubi_fp32:
                contact_jacc_clause = f"drops from {ubi_fp32:.4f} to {ubi_only:.4f}"
            else:
                contact_jacc_clause = f"rises from {ubi_fp32:.4f} to {ubi_only:.4f}"
        lines.append(
            f"Contact head isolation: quantizing only esm.contact_head.regression "
            f"({contact_only.quantized_linear_layers}/{contact_only.total_linear_layers} "
            f"{contact_layer_noun}) "
            f"leaves PPPL drift at {contact_only.pppl_rel_drift:.2%} and mutation tau-b at "
            f"{contact_only.mutation_ranking.kendall_tau_b:.4f}, while Ubiquitin long-range "
            f"Top-L contact Jaccard {contact_jacc_clause}."
        )
    if all_int8 is not None and guarded is not None:
        ubi_all = all_int8.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            all_int8.contact_top_l_jaccard_mean,
        )
        ubi_guard = guarded.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            guarded.contact_top_l_jaccard_mean,
        )
        guarded_layer_noun = _linear_layer_noun(guarded.quantized_linear_layers)
        if math.isclose(ubi_guard, ubi_all, rel_tol=0.0, abs_tol=1e-12):
            guard_jacc_clause = (
                f"leaves Ubiquitin long-range Top-L contact Jaccard unchanged at {ubi_guard:.4f}"
            )
        elif ubi_guard > ubi_all:
            guard_jacc_clause = (
                f"raises Ubiquitin long-range Top-L contact Jaccard from "
                f"{ubi_all:.4f} to {ubi_guard:.4f}"
            )
        else:
            guard_jacc_clause = (
                f"lowers Ubiquitin long-range Top-L contact Jaccard from "
                f"{ubi_all:.4f} to {ubi_guard:.4f}"
            )
        lines.append(
            f"Selective fp32 guard: keeping {prefix_list!r} in fp32 keeps "
            f"{guarded.quantized_linear_layers}/{guarded.total_linear_layers} "
            f"{guarded_layer_noun} quantized and {guard_jacc_clause} "
            f"({result.n_proteins}-protein mean: "
            f"{all_int8.contact_top_l_jaccard_mean:.4f} -> "
            f"{guarded.contact_top_l_jaccard_mean:.4f})."
        )
    lines.append(f"Completed in {result.elapsed_seconds:.2f}s.")
    return "\n".join(lines)
