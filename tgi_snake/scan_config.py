"""Dense yaw-aligned height grids centred on the two articulated tracks."""
import numpy as np

SCAN_LENGTH = 1.4
SCAN_WIDTH = 0.8
SCAN_SPACING = 0.05
SCAN_LONGITUDINAL_COUNT = round(SCAN_LENGTH / SCAN_SPACING) + 1
SCAN_LATERAL_COUNT = round(SCAN_WIDTH / SCAN_SPACING) + 1
SCAN_PER_TRACK = SCAN_LONGITUDINAL_COUNT * SCAN_LATERAL_COUNT
SCAN_COUNT = 2 * SCAN_PER_TRACK
PROPRIO_DIM = 29
NAV_DIM = 8
OBS = PROPRIO_DIM + SCAN_COUNT + NAV_DIM
OBSERVATION_VERSION = "track_local_29x17x2_ame2_heading_contact_v4"


def scan_grid():
    """One grid in each track's local horizontal frame."""
    x = np.linspace(-SCAN_LENGTH / 2, SCAN_LENGTH / 2, SCAN_LONGITUDINAL_COUNT, dtype=np.float32)
    y = np.linspace(-SCAN_WIDTH / 2, SCAN_WIDTH / 2, SCAN_LATERAL_COUNT, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3)


def observation_spec():
    return {
        "observation_version": OBSERVATION_VERSION,
        "track_order": ["front_track", "back_track"],
        "length_m": SCAN_LENGTH,
        "width_m": SCAN_WIDTH,
        "spacing_m": SCAN_SPACING,
        "longitudinal_count": SCAN_LONGITUDINAL_COUNT,
        "lateral_count": SCAN_LATERAL_COUNT,
        "points_per_track": SCAN_PER_TRACK,
        "scan_count": SCAN_COUNT,
        "obs_dim": OBS,
        "goal_features": ["local_forward_m", "local_left_m", "bearing_sin", "bearing_cos", "remaining_fraction",
                          "desired_heading_sin", "desired_heading_cos", "floor_contact_fraction"],
    }


def require_observation_version(checkpoint):
    if checkpoint.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError(
            f"Checkpoint observation layout is incompatible: expected {SCAN_COUNT} "
            f"terrain points and {OBS} input features. Start a new training run."
        )
