"""Wireless channel profiles and 100 ms shadowing/fading trace stubs (Spec v3.0 Section 7.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadioProfile:
    """Radio access profile parameters."""

    name: str
    uplink_min_bps: float
    uplink_max_bps: float
    tx_power_dbm: float
    access_delay_s: float


def sample_rayleigh_rate_bps(
    median_rate_bps: float,
    rng: np.random.Generator,
    shadow_std_db: float = 4.0,
) -> float:
    """Sample instantaneous uplink throughput under log-normal shadowing + Rayleigh fading."""
    shadow_linear = 10.0 ** (rng.normal(0.0, shadow_std_db) / 10.0)
    rayleigh_gain = float(rng.exponential(1.0))
    return max(1e3, median_rate_bps * shadow_linear * rayleigh_gain)
