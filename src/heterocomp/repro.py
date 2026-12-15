"""Reproducibility helpers: independent RNG streams and config fingerprints."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

RNG_STREAM_MODES = ("split", "legacy")

# Keys that change where files live, not what is computed; excluded from the protocol hash.
_NON_PROTOCOL_KEYS = ("paths", "runtime")


class RunRngs:
    """Random streams for one FL run.

    ``split`` (default): tiers, client selection, channel, CSI-estimation noise and each client's
    mini-batches get their own stream spawned from ``SeedSequence(seed)``. Changing one factor
    (for example turning CSI noise on) then leaves every other draw unchanged, so a comparison
    between two settings at the same seed differs only in that factor.

    ``legacy``: one shared ``default_rng(seed)`` for everything, exactly as before this class
    existed. Use it only to reproduce numbers produced before the split.
    """

    def __init__(self, seed: int, num_clients: int, mode: str = "split") -> None:
        if mode not in RNG_STREAM_MODES:
            raise ValueError(f"rng_streams must be one of {RNG_STREAM_MODES}, got {mode!r}")
        self.mode = mode
        if mode == "legacy":
            shared = np.random.default_rng(seed)
            self.tiers = shared
            self.selection = shared
            self.channel = shared
            self.csi = shared
            self._batches = [shared] * num_clients
            return
        tiers_ss, sel_ss, chan_ss, csi_ss, batch_ss = np.random.SeedSequence(seed).spawn(5)
        self.tiers = np.random.default_rng(tiers_ss)
        self.selection = np.random.default_rng(sel_ss)
        self.channel = np.random.default_rng(chan_ss)
        self.csi = np.random.default_rng(csi_ss)
        self._batches = [np.random.default_rng(s) for s in batch_ss.spawn(num_clients)]

    def batches(self, client_id: int) -> np.random.Generator:
        """Mini-batch stream of one client."""
        return self._batches[client_id]


def stable_sha256(obj: Any) -> str:
    """SHA-256 of a JSON-serialisable object with sorted keys (stable across runs and machines)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def protocol_sha256(cfg: dict[str, Any]) -> str:
    """Fingerprint of the experimental protocol: the full config minus path/runtime settings."""
    return stable_sha256({k: v for k, v in cfg.items() if k not in _NON_PROTOCOL_KEYS})


def git_commit() -> str:
    """Current git commit of the source tree, with '+dirty' if there are local changes."""
    src_dir = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=src_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=src_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{sha}+dirty" if dirty else sha
