"""Configuration loader and Spec v3.0 invariant validator."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from heterocomp.systems.radio import CSI_ERROR_MODELS, validate_csi_parameters

ENV_PATH_OVERRIDES = {
    "HETEROCOMP_DATA_ROOT": "data_root",
    "HETEROCOMP_SPLIT_ROOT": "split_root",
    "HETEROCOMP_RUN_ROOT": "run_root",
    "HETEROCOMP_CHECKPOINT_ROOT": "checkpoint_root",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply optional HETEROCOMP_* environment overrides to cfg['paths']."""
    paths = cfg.setdefault("paths", {})
    for env_key, cfg_key in ENV_PATH_OVERRIDES.items():
        val = os.environ.get(env_key)
        if val:
            paths[cfg_key] = val
    return cfg


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, recursively resolving any `extends` base file."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    if "extends" in raw:
        parent_rel = raw.pop("extends")
        parent_cfg = load_config(cfg_path.parent / parent_rel)
        cfg = _deep_merge(parent_cfg, raw)
    else:
        cfg = raw

    apply_env_overrides(cfg)
    validate_spec_v3(cfg)
    return cfg


def validate_spec_v3(cfg: dict[str, Any]) -> None:
    """Verify non-negotiable Spec v3.0 invariants before any experiment starts."""
    project = cfg.get("project", {})
    if project.get("spec_version") != "v3.0":
        raise ValueError(f"Expected spec_version 'v3.0', got {project.get('spec_version')!r}")

    for name, model_cfg in cfg.get("models", {}).items():
        if model_cfg.get("params_max", 0) > 25000:
            raise ValueError(f"Model {name} exceeds 25,000 parameter cap")

    mixture = cfg.get("tier_mixture", {})
    frac_sum = (
        mixture.get("tier1_fraction", 0.0)
        + mixture.get("tier2_fraction", 0.0)
        + mixture.get("tier3_fraction", 0.0)
    )
    if abs(frac_sum - 1.0) > 1e-6:
        raise ValueError(f"tier_mixture fractions must sum to 1.0, got {frac_sum}")

    comp = cfg.get("compression", {})
    bit_set = comp.get("bit_set")
    if not isinstance(bit_set, list) or not bit_set or not set(bit_set) <= {1, 2, 4}:
        raise ValueError(
            f"compression.bit_set must be a non-empty subset of [1, 2, 4] (D3.1 lock), got {bit_set!r}"
        )
    if len(set(bit_set)) != len(bit_set):
        raise ValueError(f"compression.bit_set contains duplicate widths, got {bit_set!r}")
    if not (0.0 < float(comp.get("delta_min", 0.0)) < 1.0):
        raise ValueError("compression.delta_min must lie in (0, 1)")
    unified = comp.get("unified", {}) or {}
    sparse_bits = unified.get("sparse_bits", [1, 2, 4])
    if not isinstance(sparse_bits, list) or not sparse_bits or not set(sparse_bits) <= {1, 2, 4}:
        raise ValueError(
            f"compression.unified.sparse_bits must be a non-empty subset of [1, 2, 4], got {sparse_bits!r}"
        )
    if len(set(sparse_bits)) != len(sparse_bits):
        raise ValueError(
            f"compression.unified.sparse_bits contains duplicate widths, got {sparse_bits!r}"
        )
    ratios = list(unified.get("sparse_ratios", [0.02, 0.05, 0.10, 0.25])) + list(
        (comp.get("capped_ratios", {}) or {}).values()
    )
    if any(not (0.0 < float(r) <= 1.0) for r in ratios):
        raise ValueError(f"compression sparse/capped ratios must lie in (0, 1], got {ratios!r}")

    rng_mode = cfg.get("federated", {}).get("rng_streams", "split")
    if rng_mode not in ("split", "legacy"):
        raise ValueError(f"federated.rng_streams must be 'split' or 'legacy', got {rng_mode!r}")

    csi_cfg = cfg.get("csi", {}) or {}
    if not isinstance(csi_cfg, dict):
        raise ValueError("csi must be a mapping")
    csi_model = csi_cfg.get("error_model", "uniform")
    if csi_model not in CSI_ERROR_MODELS:
        raise ValueError(f"csi.error_model must be one of {CSI_ERROR_MODELS}, got {csi_model!r}")
    try:
        csi_sigma = float(csi_cfg.get("sigma", 0.0))
        csi_backoff = float(csi_cfg.get("backoff_factor", 1.0))
        csi_uniform_frac = float(csi_cfg.get("uniform_error_frac", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"csi numeric fields must be finite numbers: {exc}") from exc
    validate_csi_parameters(
        str(csi_model),
        rate_est_error_frac=csi_uniform_frac,
        error_sigma=csi_sigma,
        backoff_factor=csi_backoff,
    )

    deadlines_cfg = cfg.get("deadlines", {}) or {}
    if not isinstance(deadlines_cfg, dict):
        raise ValueError("deadlines must be a mapping")
    if "enforce_energy_cap" in deadlines_cfg and not isinstance(
        deadlines_cfg["enforce_energy_cap"], bool
    ):
        raise ValueError(
            "deadlines.enforce_energy_cap must be a boolean, "
            f"got {deadlines_cfg['enforce_energy_cap']!r}"
        )

    logging_cfg = cfg.get("logging", {})
    if not logging_cfg.get("log_simulated_and_host_separately", False):
        raise ValueError("Spec v3.0 requires strict sim_* vs host_* metric separation")
