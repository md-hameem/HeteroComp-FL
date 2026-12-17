"""Shared typed contracts across Track 1 (Systems/FL), Track 2 (Compression/Baselines), and Track 3 (Data/Eval)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class NoUpdateReason(StrEnum):
    """Explicit Spec v3.0 reason codes when a client emits `no_update`."""

    ENERGY_EXCEEDED = "energy_exceeded"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CONTRACTION_INFEASIBLE = "contraction_infeasible"
    ZERO_RESIDUAL = "zero_residual"


@dataclass(frozen=True)
class HardwareTier:
    """Device compute and power profile for a client tier."""

    name: str
    device: str
    effective_flops: float
    active_power_w: float
    max_energy_j: float
    circuit_power_w: float = 0.0


@dataclass(frozen=True)
class ChannelSample:
    """Instantaneous uplink channel state for a single client in one round."""

    rate_bps: float
    access_delay_s: float
    deadline_s: float


@dataclass
class CompressionResult:
    """Output of the joint (k_i, b_i) empirical-MSE compression controller."""

    valid_update: bool
    k: int
    bit_width: int | None
    wire_bits: int
    compressed_delta: Any | None
    scale_a: float = 0.0
    # Second 32-bit metadata value for bit_width == 2: Dual-Init c1/c2 are (scale_a, scale_b).
    scale_b: float | None = None
    alpha_guard: float | None = None
    guard_triggered: bool = False
    reason_code: NoUpdateReason | None = None
    empirical_mse: float | None = None
    realized_delta: float | None = None
    arm_name: str | None = None
    # Sorted selected coordinate indices for sparse updates; None for dense updates.
    selected_indices: Any | None = None
    host_controller_time_ms: float = 0.0
    host_topk_time_ms: float = 0.0


@dataclass(frozen=True)
class SimMetrics:
    """Simulated IoT network, compute, and energy metrics (strictly separate from host_*)."""

    sim_comp_time_s: float
    sim_tx_time_s: float
    sim_energy_j: float
    sim_tx_bytes: int
    sim_deadline_miss: bool


@dataclass(frozen=True)
class HostMetrics:
    """Host Flower execution metrics (strictly separate from sim_*)."""

    host_round_wall_clock_s: float
    host_controller_time_ms: float
    host_topk_time_ms: float


@dataclass
class RoundTelemetry:
    """Aggregated round record logged to round_metrics.jsonl."""

    round_idx: int
    active_clients: int
    no_update_clients: int
    sim_total_bytes: int
    host_round_wall_clock_s: float
    eval_score: float | None = None
    ema_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
