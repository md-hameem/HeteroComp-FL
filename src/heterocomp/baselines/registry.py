"""Registry of the 7 Spec v3.0 baselines (Section 4.2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata describing baseline protocol parity rules."""

    name: str
    uses_error_feedback: bool
    matched_bytes_required: bool
    notes: str


BASELINE_SPECS: dict[str, BaselineSpec] = {
    "fedavg": BaselineSpec("fedavg", False, False, "Uncompressed weighted averaging"),
    "fedprox": BaselineSpec("fedprox", False, False, "Proximal mu in {0.001, 0.01, 0.1}"),
    "scaffold": BaselineSpec("scaffold", False, False, "Skip control-variate update on no_update"),
    "topk": BaselineSpec("topk", True, True, "Fixed k matched within +-2% average bytes"),
    "qsgd": BaselineSpec("qsgd", True, True, "Stochastic uniform quantization (default b=4)"),
    "fedsparq": BaselineSpec(
        "fedsparq", True, True, "EMA threshold + FP16; disable FedProx/momentum in main table"
    ),
    "adamc": BaselineSpec(
        "adamc", True, True, "Single-server adaptive compression ratio matched +-2% bytes"
    ),
}


def list_baselines() -> list[str]:
    """Return ordered list of registered baseline names."""
    return list(BASELINE_SPECS.keys())
