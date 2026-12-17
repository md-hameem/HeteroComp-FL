"""Archived name kept as a thin compatibility shim for the canonical D3.1 controller.

``JointCompressionController`` was the legacy duplicate pipeline (fixed-width
indices and a residual-norm cap on misses). Under D3.1 all callers use
``UnifiedRDController``; this wrapper delegates to it so no legacy compression
or residual rule remains reachable.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from heterocomp.compression.unified import UnifiedRDController
from heterocomp.types import CompressionResult, NoUpdateReason


class JointCompressionController:
    """Deprecated alias delegating to :class:`UnifiedRDController`."""

    def __init__(
        self,
        bit_set: Sequence[int] = (1, 2, 4),
        delta_min: float = 0.05,
        lambda_rd: float = 2.5,
        clipping_percentile: float = 99.9,
        staleness_decay: float = 0.9,
        residual_norm_cap_multiplier: float = 5.0,
        eps: float = 1e-12,
        sparse_ratios: Sequence[float] = (0.02, 0.05, 0.10, 0.25),
    ) -> None:
        self.bit_set = tuple(sorted(int(b) for b in bit_set))
        # Retained only so old configs can be inspected; D3.1 has no residual cap.
        self.residual_norm_cap_multiplier = float(residual_norm_cap_multiplier)
        self._delegate = UnifiedRDController(
            lambda_rd=float(lambda_rd),
            delta_min=float(delta_min),
            sparse_ratios=sparse_ratios,
            sparse_bits=self.bit_set,
            clipping_percentile=float(clipping_percentile),
            staleness_decay=float(staleness_decay),
            eps=float(eps),
        )

    def compress(
        self,
        gradient: torch.Tensor,
        residual: torch.Tensor,
        b_max: int,
        infeasible_reason: NoUpdateReason | None = None,
    ) -> tuple[CompressionResult, torch.Tensor]:
        """Delegate to the unified gross-budget controller (``b_max`` is total wire bits)."""
        return self._delegate.compress(
            gradient=gradient,
            residual=residual,
            total_bit_budget=int(b_max),
            infeasible_reason=infeasible_reason,
        )
