"""Track 1 (Systems): Hardware tiers, radio fading profiles, and exact payload budget solver."""

from heterocomp.systems.budget import compute_max_payload_bits
from heterocomp.systems.hardware import load_hardware_tiers

__all__ = ["compute_max_payload_bits", "load_hardware_tiers"]
