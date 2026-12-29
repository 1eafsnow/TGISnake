"""Single terrain-scan and observation specification for all entry points."""
import numpy as np

SCAN_FORWARD = 5.0
SCAN_BACKWARD = 2.0
SCAN_WIDTH = 2.0
SCAN_SPACING = 0.2
SCAN_LONGITUDINAL_COUNT = round((SCAN_FORWARD + SCAN_BACKWARD) / SCAN_SPACING) + 1
SCAN_LATERAL_COUNT = round(SCAN_WIDTH / SCAN_SPACING) + 1
SCAN_COUNT = SCAN_LONGITUDINAL_COUNT * SCAN_LATERAL_COUNT
PROPRIO_DIM = 29
NAV_DIM = 5
OBS = PROPRIO_DIM + SCAN_COUNT + NAV_DIM
OBSERVATION_VERSION = "terrain_5m_front_2m_back_2m_wide_0p2m_v2"


def scan_grid():
    """Robot-local grid; the model's forward direction is negative X."""
    x = np.linspace(-SCAN_FORWARD, SCAN_BACKWARD, SCAN_LONGITUDINAL_COUNT, dtype=np.float32)
    y = np.linspace(-SCAN_WIDTH / 2, SCAN_WIDTH / 2, SCAN_LATERAL_COUNT, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3)


def observation_spec():
    return {
        "observation_version": OBSERVATION_VERSION,
        "front_m": SCAN_FORWARD,
        "rear_m": SCAN_BACKWARD,
        "width_m": SCAN_WIDTH,
        "spacing_m": SCAN_SPACING,
        "longitudinal_count": SCAN_LONGITUDINAL_COUNT,
        "lateral_count": SCAN_LATERAL_COUNT,
        "scan_count": SCAN_COUNT,
        "obs_dim": OBS,
    }


def require_observation_version(checkpoint):
    if checkpoint.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError(
            f"Checkpoint observation layout is incompatible: expected {SCAN_COUNT} "
            f"terrain points and {OBS} input features. Start a new training run "
            "with the updated scan grid; old 125-point checkpoints cannot be loaded directly."
        )
