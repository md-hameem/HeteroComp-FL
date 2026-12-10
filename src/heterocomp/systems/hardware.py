"""Hardware tier definitions calibrated to Spec v3.0 Section 7.1."""

from __future__ import annotations

from typing import Any

from heterocomp.types import HardwareTier


def load_hardware_tiers(cfg: dict[str, Any]) -> dict[str, HardwareTier]:
    """Build HardwareTier objects from the frozen `hardware_tiers` config block."""
    tiers: dict[str, HardwareTier] = {}
    for key, raw in cfg["hardware_tiers"].items():
        tiers[key] = HardwareTier(
            name=key,
            device=str(raw["device"]),
            effective_flops=float(raw["effective_mflops"]) * 1e6,
            active_power_w=float(raw["active_power_w"]),
            max_energy_j=float(raw["max_energy_j"]),
        )
    return tiers


def compute_local_compute_time_s(local_steps: int, flops_per_step: float, tier: HardwareTier) -> float:
    """Eq. (5.1): T_i^comp = (S * W_i) / F_i."""
    return (local_steps * flops_per_step) / tier.effective_flops
