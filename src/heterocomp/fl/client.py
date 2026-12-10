"""Flower ClientApp integration stub (Track 1 owner).

Must strictly separate `sim_*` metrics from `host_*` execution timings.
"""

from __future__ import annotations

from heterocomp.types import CompressionResult, HostMetrics, SimMetrics


def build_client_metrics(
    sim: SimMetrics,
    host: HostMetrics,
    comp: CompressionResult,
) -> dict[str, float | int | bool | str]:
    """Package per-client telemetry with Spec v3.0 `sim_*` and `host_*` prefixes."""
    return {
        "sim_comp_time_s": sim.sim_comp_time_s,
        "sim_tx_time_s": sim.sim_tx_time_s,
        "sim_energy_j": sim.sim_energy_j,
        "sim_tx_bytes": sim.sim_tx_bytes,
        "sim_deadline_miss": sim.sim_deadline_miss,
        "host_controller_time_ms": host.host_controller_time_ms,
        "host_topk_time_ms": host.host_topk_time_ms,
        "valid_update": comp.valid_update,
        "k": comp.k,
        "bit_width": comp.bit_width or 0,
        "reason_code": comp.reason_code.value if comp.reason_code else "ok",
    }
