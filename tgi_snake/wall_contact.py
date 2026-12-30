"""Identify robot-wall contacts independently of floor and obstacle contacts."""
import numpy as np


def wall_geometry_mask(mapping, shape_labels, wall_count):
    """Convert per-world MuJoCo geom -> Newton shape IDs into wall flags."""
    is_wall = np.array([
        str(label).rsplit("/", 1)[-1].startswith("wall_")
        for label in shape_labels
    ], dtype=bool)
    mapping = np.asarray(mapping)
    valid = (mapping >= 0) & (mapping < len(is_wall))
    walls = valid & is_wall[np.clip(mapping, 0, len(is_wall) - 1)]
    if not np.all(walls.sum(axis=1) == wall_count):
        raise RuntimeError("Newton wall geometry mapping is incomplete")
    return walls


def robot_wall_pairs(robot, wall, valid):
    """Accept either geom order, but require one robot and one wall geom."""
    return valid & ((robot[:, 0] & wall[:, 1]) | (wall[:, 0] & robot[:, 1]))
