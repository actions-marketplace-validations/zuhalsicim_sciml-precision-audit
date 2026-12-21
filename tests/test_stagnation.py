# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for 1D sweep monotonicity, zero-step plateau stagnation, and array guards."""

from __future__ import annotations

import pytest
import torch

from sciml_precision_audit import ranking_fidelity_audit, sweep_monotonicity_audit


def test_sweep_monotonicity_catches_plateaus_drops_and_exact_derivative_rel_mae() -> None:
    x_grid = [0.0, 1.0, 2.0, 4.0, 5.0]
    y_ref = [0.0, 2.0, 4.0, 8.0, 10.0]
    y_cand = [0.0, 2.0, 2.0, 1.0, 6.0]

    report = sweep_monotonicity_audit(
        x_grid=x_grid,
        y_ref=y_ref,
        y_cand=y_cand,
        expected_direction="increasing",
        flat_tol=1e-9,
    )

    expected_deriv_rel_mae = 7.5 / 8.0
    expected_max_drift = 7.0
    expected_mean_drift = (0.0 + 0.0 + 2.0 + 7.0 + 4.0) / 5.0

    assert report.n_steps == 4
    assert report.zero_step_plateaus == 1
    assert report.violations == 1
    assert report.violation_rate == pytest.approx(0.25)
    assert report.plateau_rate == pytest.approx(0.25)
    assert report.derivative_rel_mae == pytest.approx(expected_deriv_rel_mae, rel=1e-12)
    assert report.max_abs_drift == pytest.approx(expected_max_drift, rel=1e-12)
    assert report.mean_abs_drift == pytest.approx(expected_mean_drift, rel=1e-12)
    assert report["violations"] == 1
    assert report.to_dict()["zero_step_plateaus"] == 1


def test_sweep_monotonicity_decreasing_and_tensor_inputs() -> None:
    x_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0])
    y_ref = torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0])
    y_cand = torch.tensor([10.0, 10.0, 5.0, 6.0, 2.0])

    report = sweep_monotonicity_audit(
        x_grid=x_grid,
        y_ref=y_ref,
        y_cand=y_cand,
        expected_direction="decreasing",
    )

    assert report.n_steps == 4
    assert report.zero_step_plateaus == 1
    assert report.violations == 1
    assert report.violation_rate == pytest.approx(0.25)


def test_float32_stagnation_around_large_offset_detected_as_plateaus() -> None:
    x_grid = [float(i) for i in range(9)]
    base = 288.15
    delta = 5.0e-6
    y_ref = [base + i * delta for i in range(9)]
    y_fp32 = [
        float(torch.tensor(base, dtype=torch.float32) + torch.tensor(i * delta, dtype=torch.float32))
        for i in range(9)
    ]

    report = sweep_monotonicity_audit(x_grid, y_ref, y_fp32, expected_direction="increasing")
    assert report.zero_step_plateaus >= 6
    assert report.plateau_rate >= 0.75


def test_sweep_monotonicity_validation_errors() -> None:
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], expected_direction="flat")
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 2.0])


def test_non_1d_tensors_and_arrays_raise_value_error() -> None:
    class FakeTensor:
        def __init__(self, data: object, ndim: int | None = None, shape: tuple[int, ...] | None = None) -> None:
            self._data = data
            if ndim is not None:
                self.ndim = ndim
            if shape is not None:
                self.shape = shape

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def tolist(self) -> object:
            return self._data

    class FakeArray:
        def __init__(self, data: object, ndim: int | None = None) -> None:
            self._data = data
            if ndim is not None:
                self.ndim = ndim

        def tolist(self) -> object:
            return self._data

    non_1d_tensors = [
        torch.tensor(1.0),
        torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
        torch.tensor([[0.1], [0.2]]),
        torch.empty((0, 2)),
        torch.zeros((1, 2, 2)),
    ]
    for bad in non_1d_tensors:
        with pytest.raises(ValueError, match="ref_scores must be a 1D sequence."):
            ranking_fidelity_audit(bad, [0.1, 0.2, 0.3, 0.4])
        with pytest.raises(ValueError, match="y_cand must be a 1D sequence."):
            sweep_monotonicity_audit([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], bad)

    for bad_fake in (
        FakeTensor(1.0, ndim=0),
        FakeTensor(1.0),
        FakeTensor([[0.1, 0.2], [0.3, 0.4]], shape=(2, 2)),
        FakeTensor([[0.1, 0.2], [0.3, 0.4]]),
        FakeTensor([], ndim=2),
    ):
        with pytest.raises(ValueError, match="cand_scores must be a 1D sequence."):
            ranking_fidelity_audit([0.1, 0.2, 0.3, 0.4], bad_fake)

    for bad_array in (
        FakeArray(1.0, ndim=0),
        FakeArray(1.0),
        FakeArray([[0.1, 0.2], [0.3, 0.4]], ndim=2),
        FakeArray([], ndim=2),
    ):
        with pytest.raises(ValueError, match="ref_scores must be a 1D sequence."):
            ranking_fidelity_audit(bad_array, [0.1, 0.2, 0.3, 0.4])

    ok_tensor = FakeTensor([0.1, 0.2, 0.3], ndim=1)
    ok_array = FakeArray([0.1, 0.2, 0.3], ndim=1)
    assert ok_tensor.detach().cpu().tolist() == [0.1, 0.2, 0.3]
    assert ok_array.tolist() == [0.1, 0.2, 0.3]
    report = ranking_fidelity_audit(ok_tensor, ok_array)
    assert report.kendall_tau_b == pytest.approx(1.0)
