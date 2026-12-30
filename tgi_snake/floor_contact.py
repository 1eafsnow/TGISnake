"""Resolve actual floor-to-shell contact pairs, independently of pad contacts."""
import numpy as np

# Group 0 includes the base and connecting-link collision shells.
SHELL_GROUPS = {
    "base_link_collision": 0,
    "front_link_collision": 0,
    "back_link_collision": 0,
    "front_track_collision": 1,
    "back_track_collision": 2,
}
GROUND_GROUPS = 3


def floor_shell_mapping(mapping, shape_labels):
    """Return floor flags and shell group IDs in the per-world MuJoCo geom table."""
    names = [str(label).rsplit("/", 1)[-1] for label in shape_labels]
    is_floor = np.array([name == "floor" for name in names], dtype=bool)
    group = np.array([SHELL_GROUPS.get(name, -1) for name in names], dtype=np.int64)
    mapping = np.asarray(mapping)
    valid = (mapping >= 0) & (mapping < len(names))
    safe = np.clip(mapping, 0, len(names) - 1)
    floor = valid & is_floor[safe]
    shells = np.where(valid, group[safe], -1)
    if not np.all(floor.sum(axis=1) == 1):
        raise RuntimeError("Expected exactly one floor geometry per Newton world")
    for i in range(GROUND_GROUPS):
        if not np.all((shells == i).sum(axis=1) == sum(g == i for g in SHELL_GROUPS.values())):
            raise RuntimeError("Newton shell geometry mapping is incomplete")
    return floor, shells


def floor_pair_groups(xp, floor, shells, valid):
    """Accept both geom orders; exclude pads, obstacle pairs and invalid contacts."""
    group = xp.where(floor[:, 0], shells[:, 1],
                     xp.where(floor[:, 1], shells[:, 0], -1))
    return xp.where(valid, group, -1)
