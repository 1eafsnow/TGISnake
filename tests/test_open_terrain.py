import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from tgi_snake.model import write_scene
from tgi_snake.terrain import OpenTerrain, episode_seed, make_terrain, add_terrain_arguments


class OpenTerrainTests(unittest.TestCase):
    def test_seeded_obstacles_and_targets(self):
        relative_headings = []
        distances = []
        for seed in range(100):
            terrain = OpenTerrain(episode_seed(42, seed))
            self.assertEqual(len(terrain.boxes), 20)
            self.assertEqual(len(terrain.walls), 0)
            self.assertTrue(3 <= terrain.length <= 10)
            distances.append(terrain.length)
            bearing = np.arctan2(terrain.goal[1], terrain.goal[0])
            relative_headings.append((bearing - terrain.spawn_heading + np.pi) % (2 * np.pi) - np.pi)
            np.testing.assert_array_equal(terrain.bounds, [[-12, -12], [12, 12]])
            self.assertTrue(terrain.obstacles[0].contains(terrain.goal / 2))
            for box in terrain.obstacles:
                self.assertTrue(0.05 <= box.height <= 0.20)
                self.assertGreaterEqual(np.linalg.norm(box.xy - terrain.spawn), 0.95 + np.linalg.norm(box.half))
                self.assertGreaterEqual(np.linalg.norm(box.xy - terrain.goal), 0.95 + np.linalg.norm(box.half))
            self.assertAlmostEqual(float(terrain.project(terrain.spawn)[0]), 0)
            self.assertAlmostEqual(float(terrain.project(terrain.goal)[0]), terrain.length)
        # All four 90-degree relative heading sectors must occur.
        counts, _ = np.histogram(relative_headings, bins=np.linspace(-np.pi, np.pi, 5))
        self.assertTrue(np.all(counts > 10), counts)
        self.assertGreater(max(distances), 9.5)
        a, b = OpenTerrain(12), OpenTerrain(12)
        np.testing.assert_array_equal(a.goal, b.goal)
        self.assertEqual(a.spawn_heading, b.spawn_heading)
        np.testing.assert_array_equal(a.raster()[1], b.raster()[1])

    def test_flat_and_scene(self):
        flat = OpenTerrain(2, 0)
        self.assertFalse(flat.raster()[1].any())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "world.xml"
            write_scene(OpenTerrain(2), path)
            world = ET.parse(path).getroot().find("worldbody")
            for joint in world.findall(".//joint"):
                self.assertEqual(joint.get("limited"), "true")
                np.testing.assert_allclose([float(x) for x in joint.get("range").split()], [-np.pi/2, np.pi/2])
            self.assertEqual(len(world.findall("geom")), 21)
            self.assertFalse(any(g.get("name").startswith("wall") for g in world.findall("geom")))

    def test_default_and_custom_cli(self):
        import argparse
        parser = argparse.ArgumentParser()
        add_terrain_arguments(parser)
        args = parser.parse_args([])
        self.assertEqual((args.arena_size, args.goal_min_distance, args.goal_max_distance), (24., 3., 10.))
        terrain = make_terrain("open", 7)
        self.assertEqual(len(terrain.obstacles), 20)
        terrain = make_terrain("open", 7, 4, 12., 3., 5.)
        self.assertTrue(3 <= terrain.length <= 5)
        self.assertEqual(len(terrain.obstacles), 4)

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            OpenTerrain(1, 12, 4.0)
