"""Wireless channel profiles and 100 ms shadowing/fading trace stubs (Spec v3.0 Section 7.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CSI_ERROR_MODELS = ("uniform", "gaussian_log_normal")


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


def validate_csi_parameters(
    model: str,
    *,
    rate_est_error_frac: float = 0.0,
    error_sigma: float = 0.0,
    backoff_factor: float = 1.0,
) -> None:
    """Validate one CSI estimation-error configuration (shared by config and runner)."""
    if model not in CSI_ERROR_MODELS:
        raise ValueError(f"csi.error_model must be one of {CSI_ERROR_MODELS}, got {model!r}")
    if not math.isfinite(backoff_factor) or not (0.0 < float(backoff_factor) <= 1.0):
        raise ValueError("csi.backoff_factor must be finite and lie in (0, 1]")
    if not math.isfinite(rate_est_error_frac) or not (
        0.0 <= float(rate_est_error_frac) < 1.0
    ):
        raise ValueError("rate_est_error_frac must be finite and lie in [0, 1)")
    if not math.isfinite(error_sigma) or not (0.0 <= float(error_sigma) <= 1.0):
        raise ValueError("csi error_sigma must be finite and lie in [0, 1]")


def sample_csi_rate_estimate(
    true_rate_bps: float,
    rng: np.random.Generator,
    *,
    model: str = "uniform",
    rate_est_error_frac: float = 0.0,
    error_sigma: float = 0.0,
    backoff_factor: float = 1.0,
) -> tuple[float, float]:
    """Sample a CSI rate estimate and apply the backoff safety factor.

    Returns ``(raw_est_rate_bps, backed_off_est_rate_bps)``.

    * ``uniform`` (legacy, bounded): ``raw = true * (1 + U(-f, f))`` where
      ``f = rate_est_error_frac``.  This is the historical bake-off model where a
      backoff larger than the maximum positive error (e.g. ``0.85 * 1.15 < 1``)
      makes deadline misses impossible by construction.
    * ``gaussian_log_normal`` (pre-registered Pilot v6): the log CSI error is
      Gaussian, ``log(raw / true) ~ N(0, sigma^2)``, so the multiplicative
      estimate is log-normal, ``raw = true * exp(sigma * z)`` with
      ``z ~ N(0, 1)``.  ``sigma`` is the standard deviation of the log-ratio
      (not an absolute bps error and not a linear additive Gaussian error).
      The error is unbounded and can overestimate the true rate; after backoff
      ``est > true`` whenever ``z > ln(1 / backoff_factor) / sigma``, so
      true-channel deadline misses remain possible and must be reported.

    Both models clamp the raw estimate and the final estimate to at least 1e3 bps.
    A zero error configuration consumes no RNG draw, preserving split-stream CRN.
    """
    validate_csi_parameters(
        model,
        rate_est_error_frac=rate_est_error_frac,
        error_sigma=error_sigma,
        backoff_factor=backoff_factor,
    )
    if not math.isfinite(true_rate_bps) or true_rate_bps <= 0.0:
        raise ValueError("true_rate_bps must be positive and finite")

    if model == "uniform":
        if rate_est_error_frac > 0.0:
            est_noise = float(rng.uniform(-rate_est_error_frac, rate_est_error_frac))
            raw_est_bps = max(1e3, true_rate_bps * (1.0 + est_noise))
        else:
            raw_est_bps = max(1e3, true_rate_bps)
    else:
        if error_sigma > 0.0:
            log_ratio = float(rng.normal(0.0, error_sigma))
            raw_est_bps = max(1e3, true_rate_bps * math.exp(log_ratio))
        else:
            raw_est_bps = max(1e3, true_rate_bps)
    est_rate_bps = max(1e3, raw_est_bps * float(backoff_factor))
    return raw_est_bps, est_rate_bps
