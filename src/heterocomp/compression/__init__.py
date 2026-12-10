"""Track 2 (Compression): Exact wire-bit accounting, quantizer, and joint (k_i, b_i) controller."""

from heterocomp.compression.controller import JointCompressionController
from heterocomp.compression.wire_bits import max_feasible_k, payload_index_bits, total_wire_bits

__all__ = [
    "JointCompressionController",
    "max_feasible_k",
    "payload_index_bits",
    "total_wire_bits",
]
