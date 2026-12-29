import unittest
import numpy as np
from tgi_snake.terrain import Corridor, RESOLUTION, episode_seed
from tgi_snake.replay_history import MapHistory


class RandomMapTests(unittest.TestCase):
    def test_seed_stream_and_shapes(self):
        seeds = [episode_seed(42, i) for i in range(60)]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertEqual(seeds, [episode_seed(42, i) for i in range(60)])
        self.assertTrue(set(seeds).isdisjoint(episode_seed(1000003, i) for i in range(60)))
        bend_counts, turn_patterns = set(), set()
        for seed in seeds:
            c = Corridor(seed, 12)
            angles = np.diff(c.headings)
            bend_counts.add(len(angles))
            turn_patterns.add(tuple(np.sign(angles)))
            self.assertTrue(np.all(np.abs(angles) <= np.pi/2))
            self.assertTrue(np.all(np.diff(c.points[:, 0]) > 0))
            self.assertTrue(np.all(np.diff(c._obstacle_stations) >= 0.9))
            for b in c.obstacles:
                self.assertGreaterEqual(b.height, 0.05)
                self.assertLessEqual(b.height, 0.20)
                corners = np.array([[i*b.half[0], j*b.half[1]]
                                    for i in (-1, 1) for j in (-1, 1)])
                rot = np.array([[np.cos(b.yaw), -np.sin(b.yaw)],
                                [np.sin(b.yaw), np.cos(b.yaw)]])
                self.assertTrue(np.all(c.project(b.xy + corners@rot.T)[1] <= 0.47))
        self.assertGreaterEqual(len(bend_counts), 3)
        self.assertGreater(len(turn_patterns), 10)

    def test_deterministic_and_raster(self):
        c = Corridor(episode_seed(42, 5))
        other = Corridor(episode_seed(42, 5))
        np.testing.assert_array_equal(c.points, other.points)
        low, h = c.raster()
        np.testing.assert_array_equal(h, other.raster()[1])
        x, y = np.meshgrid(low[0] + np.arange(h.shape[1])*RESOLUTION,
                           low[1] + np.arange(h.shape[0])*RESOLUTION)
        xy = np.stack((x, y), -1)
        # Compare optimized raster against direct geometry evaluation at each cell.
        expected = np.zeros_like(h)
        for b in c.boxes:
            mask = b.contains(xy)
            expected[mask] = np.maximum(expected[mask], b.height)
        np.testing.assert_array_equal(h, expected)


class ReplayHistoryTests(unittest.TestCase):
    def test_ring_wrap_and_terrain_retention(self):
        h = MapHistory(10, max_maps=5)
        a, b, c = object(), object(), object()
        h.append(0, 3, a)
        h.append(0, 3, a)
        h.append(1, 5, b)
        self.assertEqual([(s.start, s.stop) for s in h.spans], [(1, 6), (6, 11)])
        h.append(2, 6, c)
        self.assertEqual([(s.start, s.stop) for s in h.spans], [(7, 11), (11, 17)])
        for _ in range(30):
            span = h.choose()
            self.assertIs(span.terrain, {1: b, 2: c}[span.round_index])
            self.assertGreaterEqual(span.start, h.total-h.capacity)
            self.assertLessEqual(span.stop, h.total)

    def test_map_limit(self):
        h = MapHistory(100, max_maps=2)
        for i in range(5):
            h.append(i, 3, object())
        self.assertEqual([s.round_index for s in h.spans], [3, 4])

    def test_same_round_rejects_different_terrain(self):
        h = MapHistory(10)
        h.append(0, 1, object())
        with self.assertRaises(ValueError):
            h.append(0, 1, object())


if __name__ == "__main__":
    unittest.main()
