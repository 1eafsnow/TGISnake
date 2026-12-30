import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from tgi_snake.model import write_scene
from tgi_snake.terrain import OpenTerrain, episode_seed


class OpenTerrainTests(unittest.TestCase):
    def test_seeded_obstacles_and_targets(self):
        for seed in range(100):
            terrain = OpenTerrain(episode_seed(42, seed), 12)
            self.assertEqual(len(terrain.boxes), 12)
            self.assertEqual(len(terrain.walls), 0)
            self.assertTrue(3 <= terrain.length <= 5)
            self.assertTrue(terrain.obstacles[0].contains(terrain.goal / 2))
            for box in terrain.obstacles:
                self.assertTrue(0.05 <= box.height <= 0.20)
                self.assertGreaterEqual(np.linalg.norm(box.xy - terrain.spawn), 0.95 + np.linalg.norm(box.half))
                self.assertGreaterEqual(np.linalg.norm(box.xy - terrain.goal), 0.95 + np.linalg.norm(box.half))
            self.assertAlmostEqual(float(terrain.project(terrain.spawn)[0]), 0)
            self.assertAlmostEqual(float(terrain.project(terrain.goal)[0]), terrain.length)
        a, b = OpenTerrain(12), OpenTerrain(12)
        np.testing.assert_array_equal(a.goal, b.goal)
        np.testing.assert_array_equal(a.raster()[1], b.raster()[1])

    def test_flat_and_scene(self):
        flat = OpenTerrain(2, 0)
        self.assertFalse(flat.raster()[1].any())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "world.xml"
            write_scene(OpenTerrain(2, 12), path)
            world = ET.parse(path).getroot().find("worldbody")
            for joint in world.findall(".//joint"):
                self.assertEqual(joint.get("limited"), "true")
                np.testing.assert_allclose([float(x) for x in joint.get("range").split()], [-np.pi/2, np.pi/2])
            self.assertEqual(len(world.findall("geom")), 13)
            self.assertFalse(any(g.get("name").startswith("wall") for g in world.findall("geom")))

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            OpenTerrain(1, 12, 4.0)
