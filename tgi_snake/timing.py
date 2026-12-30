"""Shared physics and action timing for every simulator entry point."""
from numbers import Integral

CONTROL_HZ = 50
DT = 1.0 / CONTROL_HZ
DEFAULT_PHYSICS_HZ = 1000


def physics_substeps(physics_hz):
    """Keep integral substeps per control interval and the control rate fixed."""
    if not isinstance(physics_hz, Integral) or physics_hz < CONTROL_HZ or physics_hz % CONTROL_HZ:
        raise ValueError(f"physics_hz must be a positive integer multiple of {CONTROL_HZ}")
    return physics_hz // CONTROL_HZ
