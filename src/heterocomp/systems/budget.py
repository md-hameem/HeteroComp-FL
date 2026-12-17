"""Single gross wire-bit budget ledger (Spec v3.0 Section 5.1; D3.1 audit M1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from heterocomp.compression.wire_bits import HEADER_BITS, SCALE_BITS
from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason

# Fixed metadata that is always part of an update frame: 384-bit header + 32-bit scale.
# It is charged once inside the controller/baseline wire-bit formulas, never again by
# subtracting it from the channel capacity before compression.
MIN_UPDATE_OVERHEAD_BITS = HEADER_BITS + SCALE_BITS


@dataclass(frozen=True)
class Budget:
    """Gross wire-bit capacity for one client-round.

    All controllers, baselines, and baselines/codecs compare their exact total `wire_bits`
    (header + scale + optional 2-bit metadata + optional guard + index/value payload)
    against `total_bits`. There is no separate net-payload budget path.
    """

    total_bits: int
    energy_binding: bool
    infeasible_reason: NoUpdateReason | None

    @property
    def feasible(self) -> bool:
        return self.infeasible_reason is None and self.total_bits > 0


def compute_channel_bit_bounds(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
) -> tuple[int, bool, NoUpdateReason | None]:
    """Return gross (total_wire_bit_budget, energy_binding, infeasible_reason)."""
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


def compute_client_budget(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
) -> Budget:
    """Return the one gross `Budget` object used by every FL method path."""
    total_bits, energy_binding, reason = compute_channel_bit_bounds(tier, channel, comp_time_s)
    return Budget(total_bits=total_bits, energy_binding=energy_binding, infeasible_reason=reason)


def compute_max_payload_bits(
    tier: HardwareTier,
    channel: ChannelSample,
    comp_time_s: float,
) -> tuple[int, NoUpdateReason | None]:
    """Backward-compatible name returning the gross wire-bit budget.

    The value is the total channel capacity in bits. Controllers compare exact inclusive
    `wire_bits` against it; fixed header/scale bits are not reserved a second time.
    """
    budget = compute_client_budget(tier, channel, comp_time_s)
    return budget.total_bits, budget.infeasible_reason
