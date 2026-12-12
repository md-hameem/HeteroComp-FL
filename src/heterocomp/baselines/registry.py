"""Registry of Spec v3.1 baselines and G001 falsification comparators."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata describing baseline protocol rules."""

    name: str
    uses_error_feedback: bool
    matched_bytes_required: bool
    notes: str


BASELINE_SPECS: dict[str, BaselineSpec] = {
    "fedavg": BaselineSpec("fedavg", False, False, "Uncompressed weighted averaging"),
    "fedprox": BaselineSpec("fedprox", False, False, "Proximal mu in {0.001, 0.01, 0.1}"),
    "scaffold": BaselineSpec("scaffold", False, False, "Skip control-variate update on no_update"),
    "topk": BaselineSpec("topk", True, True, "Fixed Top-k FP32 with EF"),
    "qsgd": BaselineSpec("qsgd", True, True, "Stochastic uniform quantization (default b=4) with EF"),
    "fedsparq": BaselineSpec(
        "fedsparq", True, True, "EMA threshold + FP16 with EF; disable FedProx/momentum"
    ),
    "adamc": BaselineSpec(
        "adamc", True, True, "Single-server adaptive sparsity up to max_ratio FP32 with EF"
    ),
    "topk4_fixed": BaselineSpec(
        "topk4_fixed", True, False, "Static Top-25% + 4-bit + EF, non-adaptive to B_max"
    ),
    "topk4_capped": BaselineSpec(
        "topk4_capped", True, False, "Budget-capped min(0.25d, max_feasible_k) + 4-bit + EF"
    ),
    "fl_cate": BaselineSpec(
        "fl_cate", True, False, "Vaishnav et al. (IoT-J 2025) gain-per-bit Top-B FP32 + EF"
    ),
    "fedadaptq": BaselineSpec(
        "fedadaptq", False, False, "Hemmati et al. (DCHPC 2026) var+loss adaptive Top-K + 8b Conv/4b FC"
    ),
}


def list_baselines() -> list[str]:
    """Return ordered list of registered baseline names."""
    return list(BASELINE_SPECS.keys())
