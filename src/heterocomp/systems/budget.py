"""Exact payload bit budget solver B_i^max (Spec v3.0 Section 5.1)."""

from __future__ import annotations

import math

from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason

RESERVED_OVERHEAD_BITS = 384 + 32 + 32  # 48B header + 32b scale A_i + 32b optional alpha_i*


def compute_channel_bit_bounds(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
) -> tuple[int, bool, NoUpdateReason | None]:
    """Return (total_bit_budget, energy_binding, infeasible_reason) before subtracting headers."""
    avail_time_s = channel.deadline_s - channel.access_delay_s
    if avail_time_s <= 0.0:
        return 0, False, NoUpdateReason.DEADLINE_EXCEEDED

    b_time = channel.rate_bps * avail_time_s
    rem_energy_j = (
        tier.max_energy_j
        - tier.active_power_w * comp_time_s
        - tier.circuit_power_w * channel.access_delay_s
    )
    if rem_energy_j <= 0.0:
        return 0, True, NoUpdateReason.ENERGY_EXCEEDED

    tx_plus_circ_w = tier.active_power_w + tier.circuit_power_w
    b_eng = (rem_energy_j * channel.rate_bps) / tx_plus_circ_w
    energy_binding = b_eng < b_time
    total_bits = max(0, math.floor(min(b_time, b_eng)))
    if total_bits <= 0:
        reason = NoUpdateReason.ENERGY_EXCEEDED if energy_binding else NoUpdateReason.DEADLINE_EXCEEDED
        return 0, energy_binding, reason
    return total_bits, energy_binding, None


def compute_max_payload_bits(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
    reserved_bits: int = RESERVED_OVERHEAD_BITS,
) -> tuple[int, NoUpdateReason | None]:
    """Compute exact B_i^max from hard uplink deadline and energy cap.

    Returns (max_payload_bits, None) if feasible, or (0, NoUpdateReason) if infeasible.
    """
    total_bits, energy_binding, reason = compute_channel_bit_bounds(tier, channel, comp_time_s)
    if reason is not None:
        return 0, reason

    b_max = total_bits - reserved_bits
    if b_max <= 0:
        return 0, (NoUpdateReason.ENERGY_EXCEEDED if energy_binding else NoUpdateReason.DEADLINE_EXCEEDED)

    return b_max, None
