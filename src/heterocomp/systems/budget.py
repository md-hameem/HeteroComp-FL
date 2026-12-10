"""Exact payload bit budget solver B_i^max (Spec v3.0 Section 5.1)."""

from __future__ import annotations

import math

from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason

RESERVED_OVERHEAD_BITS = 384 + 32 + 32  # 48B header + 32b scale A_i + 32b optional alpha_i*


def compute_max_payload_bits(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
    reserved_bits: int = RESERVED_OVERHEAD_BITS,
) -> tuple[int, NoUpdateReason | None]:
    """Compute exact B_i^max from hard uplink deadline and energy cap.

    Returns (max_payload_bits, None) if feasible, or (0, NoUpdateReason) if infeasible.
    """
    avail_time_s = channel.deadline_s - channel.access_delay_s
    if avail_time_s <= 0.0:
        return 0, NoUpdateReason.DEADLINE_EXCEEDED

    b_time = channel.rate_bps * avail_time_s

    rem_energy_j = (
        tier.max_energy_j
        - tier.active_power_w * comp_time_s
        - tier.circuit_power_w * channel.access_delay_s
    )
    if rem_energy_j <= 0.0:
        return 0, NoUpdateReason.ENERGY_EXCEEDED

    tx_plus_circ_w = tier.active_power_w + tier.circuit_power_w
    b_eng = (rem_energy_j * channel.rate_bps) / tx_plus_circ_w

    b_max = math.floor(min(b_time, b_eng) - reserved_bits)
    if b_max <= 0:
        reason = (
            NoUpdateReason.DEADLINE_EXCEEDED
            if b_time <= b_eng
            else NoUpdateReason.ENERGY_EXCEEDED
        )
        return 0, reason

    return b_max, None
