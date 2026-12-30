import unittest
import numpy as np
from tgi_snake.scan_config import (SCAN_COUNT, SCAN_PER_TRACK, OBS, PROPRIO_DIM, scan_grid,
                                   observation_spec, require_observation_version)
from tgi_snake.scan_view import (
    point_cloud_arrays, SCAN_Z_OFFSET, GROUND_COLOR, OBSTACLE_COLOR, HIGH_COLOR
)


class ScanViewTests(unittest.TestCase):
    def test_points_use_queried_coordinates_and_heights(self):
        xy = np.array([[1.0, 2.0], [-1.0, 0.5], [5.0, 3.0]], dtype=np.float32)
        height = np.array([0.0, 0.12, 1.0], dtype=np.float32)
        points, colors = point_cloud_arrays(xy, height)
        np.testing.assert_array_equal(points[:, :2], xy)
        np.testing.assert_allclose(points[:, 2], height + SCAN_Z_OFFSET)
        np.testing.assert_array_equal(colors, [GROUND_COLOR, OBSTACLE_COLOR, HIGH_COLOR])
        self.assertEqual(points.dtype, np.float32)
        self.assertEqual(colors.dtype, np.uint8)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            point_cloud_arrays(np.zeros((SCAN_COUNT, 2)), np.zeros(SCAN_COUNT - 1))

    def test_grid_extent_and_spacing(self):
        points = scan_grid()
        self.assertEqual(points.shape, (493, 3))
        self.assertEqual(OBS, 1023)
        x, y = np.unique(points[:, 0]), np.unique(points[:, 1])
        self.assertEqual((len(x), len(y)), (29, 17))
        np.testing.assert_allclose([x[0], x[-1], y[0], y[-1]], [-0.7, 0.7, -0.4, 0.4])
        np.testing.assert_allclose(np.diff(x), 0.05, atol=1e-6)
        np.testing.assert_allclose(np.diff(y), 0.05, atol=1e-6)
        self.assertEqual(len(np.unique(points, axis=0)), SCAN_PER_TRACK)
        self.assertTrue(np.any(np.all(points == 0, axis=1)))

    def test_observation_version(self):
        require_observation_version(observation_spec())
        with self.assertRaisesRegex(ValueError, "986"):
            require_observation_version({})

    def test_policy_uses_same_scan(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable")
        from tgi_snake.learning import Geometry, observe, terrain_scan
        from types import SimpleNamespace

        geometry = Geometry()
        s = torch.zeros((1, 38))
        s[0, :3] = torch.tensor([1.0, 2.0, 0.3])
        s[0, 3:12] = torch.eye(3).flatten()
        terrain = SimpleNamespace(
            query=lambda xy: xy[..., 0] * 0.1 + xy[..., 1] * 0.05,
            goal=torch.tensor([1.0, 2.0]),
            goal_direction=torch.tensor([1.0, 0.0]),
            project=lambda xy: (torch.zeros(len(xy)), torch.zeros(len(xy))),
            goal_station=10.0,
        )
        xy, h, _, _ = terrain_scan(s, terrain, geometry)
        self.assertEqual(tuple(xy.shape), (1, SCAN_COUNT, 2))
        _, _, _, centers = geometry.kinematics(s, return_body_positions=True)
        centers = centers[:, geometry.track_bodies]
        torch.testing.assert_close(xy.reshape(1, 2, SCAN_PER_TRACK, 2).mean(2), centers[..., :2])
        obs = observe(s, terrain, geometry, torch.tensor([0.5]), torch.tensor([0.25]))
        self.assertEqual(tuple(obs.shape), (1, OBS))
        expected = (h.reshape(1, 2, SCAN_PER_TRACK) - centers[..., 2:3]).flatten(1)
        torch.testing.assert_close(obs[:, PROPRIO_DIM:PROPRIO_DIM+SCAN_COUNT], expected)
        self.assertEqual(float(obs[0, -4]), 0.5)
        self.assertEqual(float(obs[0, -2]), -1.0)
        self.assertEqual(float(obs[0, -1]), 0.25)
        moved = s.clone()
        moved[:, 18] = 0.5
        xy_moved, _, _, _ = terrain_scan(moved, terrain, geometry)
        self.assertFalse(torch.allclose(xy_moved[:, :SCAN_PER_TRACK], xy[:, :SCAN_PER_TRACK]))
        torch.testing.assert_close(xy_moved[:, SCAN_PER_TRACK:], xy[:, SCAN_PER_TRACK:])



if __name__ == "__main__":
    unittest.main()
