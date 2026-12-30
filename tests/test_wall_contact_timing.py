import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from tgi_snake.model import write_scene
from tgi_snake.terrain import Corridor
from tgi_snake.timing import DEFAULT_PHYSICS_HZ, DT, physics_substeps
from tgi_snake.wall_contact import wall_geometry_mask, robot_wall_pairs


class WallContactTests(unittest.TestCase):
    def test_wall_mapping(self):
        labels = ["world/floor", "world/wall_1_0", "world/obstacle_00",
                  "world/robot_collision", "world/wall_2_0"]
        mapping = np.array([[0, 1, 2, 3, 4, -1], [3, 4, 0, 2, 1, -1]])
        expected = [[False, True, False, False, True, False],
                    [False, True, False, False, True, False]]
        np.testing.assert_array_equal(wall_geometry_mask(mapping, labels, 2), expected)
        with self.assertRaises(RuntimeError):
            wall_geometry_mask(mapping, labels, 3)

    def test_pairs_and_opposing_force(self):
        robot = np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 0], [1, 0]], dtype=bool)
        wall = np.array([[0, 1], [1, 0], [0, 0], [0, 0], [1, 1], [0, 1]], dtype=bool)
        valid = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
        forces = np.array([[100, 0, 0], [-100, 0, 0], [0, 0, 500],
                           [100, 0, 0], [100, 0, 0], [100, 0, 0]])
        mask = robot_wall_pairs(robot, wall, valid)
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False])
        self.assertEqual(np.linalg.norm(forces[mask], axis=-1).sum(), 200)


class TimingTests(unittest.TestCase):
    def test_substeps_and_xml(self):
        self.assertEqual(DEFAULT_PHYSICS_HZ, 1000)
        with tempfile.TemporaryDirectory() as folder:
            for hz, expected in ((500, 10), (1000, 20), (2000, 40)):
                self.assertEqual(physics_substeps(hz), expected)
                self.assertAlmostEqual(expected / hz, DT)
                path = Path(folder) / "scene.xml"
                write_scene(Corridor(42, 0), path, physics_hz=hz)
                self.assertAlmostEqual(float(ET.parse(path).getroot().find("option").get("timestep")), 1 / hz)
        for hz in (0, -50, 999, 49, 1000.5):
            with self.assertRaises(ValueError):
                physics_substeps(hz)


if __name__ == "__main__":
    unittest.main()
