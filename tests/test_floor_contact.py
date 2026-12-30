import unittest
import numpy as np

from tgi_snake.floor_contact import floor_shell_mapping, floor_pair_groups


class FloorContactTests(unittest.TestCase):
    def test_floor_and_shell_mapping(self):
        labels = [
            "world/floor", "robot/base_link_collision", "robot/front_link_collision",
            "robot/back_link_collision", "robot/front_track_collision",
            "robot/back_track_collision", "robot/base_link_pad",
            "robot/front_track_pad1_geom", "world/obstacle_00", "world/wall_0",
        ]
        mapping = np.array([np.arange(len(labels)), np.arange(len(labels))[::-1]])
        floor, shells = floor_shell_mapping(mapping, labels)
        np.testing.assert_array_equal(floor[0], [True] + [False] * 9)
        np.testing.assert_array_equal(shells[0], [-1, 0, 0, 0, 1, 2, -1, -1, -1, -1])
        np.testing.assert_array_equal(shells[1], shells[0][::-1])
        with self.assertRaises(RuntimeError):
            floor_shell_mapping(mapping[:, 1:], labels)

    def test_floor_pair_classification(self):
        # floor-shell in both orders, pad, obstacle, self, inactive, and wall.
        floor = np.array([[1, 0], [0, 1], [1, 0], [0, 0], [0, 0], [0, 1], [0, 0]], dtype=bool)
        shells = np.array([[-1, 0], [2, -1], [-1, -1], [1, -1], [2, 0], [1, -1], [-1, 2]])
        valid = np.array([True, True, True, True, True, False, True])
        np.testing.assert_array_equal(floor_pair_groups(np, floor, shells, valid),
                                      [0, 2, -1, -1, -1, -1, -1])
