"""Track 2 (Compression): Exact wire-bit accounting, quantizer, protocol, and unified controller."""

from heterocomp.compression.controller import JointCompressionController
from heterocomp.compression.unified import UnifiedRDController
from heterocomp.compression.wire_bits import max_feasible_k, payload_index_bits, total_wire_bits

__all__ = [
    "JointCompressionController",
    "UnifiedRDController",
    "max_feasible_k",
    "payload_index_bits",
    "total_wire_bits",
]
