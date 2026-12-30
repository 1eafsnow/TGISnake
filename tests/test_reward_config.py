import unittest
import numpy as np

from tgi_snake.reward_config import RewardConfig, obstacle_count, advance_stall
from tgi_snake.terrain import Corridor, OpenTerrain

try:
    import torch
except ImportError:
    torch = None


class RewardConfigTests(unittest.TestCase):
    def test_terrain_modes(self):
        self.assertEqual(obstacle_count("corridor", 12), 0)
        self.assertEqual(obstacle_count("obstacles", 12), 12)
        self.assertEqual(len(Corridor(42, obstacle_count("corridor", 12)).obstacles), 0)
        self.assertEqual(len(Corridor(42, obstacle_count("obstacles", 12)).obstacles), 12)
        with self.assertRaises(ValueError):
            obstacle_count("unknown", 12)

    def test_stall_progress_and_terminal_precedence(self):
        config = RewardConfig(stall_seconds=0.06, stall_distance=0.1)
        ref = np.zeros(3)
        age = np.zeros(3, dtype=int)
        for step in range(3):
            ref, age, stuck = advance_stall(
                np, np.array([0.01, 0.11 * (step + 1), 0.0]), ref, age,
                np.array([False, False, True]), config, 0.02
            )
        np.testing.assert_array_equal(stuck, [True, False, False])
        np.testing.assert_array_equal(age, [3, 0, 3])

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_roll_and_pitch(self):
        from tgi_snake.learning import exp, track_roll_cost
        angles = torch.tensor([[0., 1.5, 0.], [1.5, 0., 0.], [3.14, 0., 0.]])
        rotations = exp(angles)[:, None]
        cost, fallen = track_roll_cost(rotations, 75.0)
        self.assertAlmostEqual(float(cost[0]), 0.0, places=5)
        self.assertEqual(fallen.tolist(), [False, True, True])

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_projection_matches_full_centerline(self):
        from tgi_snake.learning import Terrain
        for seed in (42, 123, 991):
            corridor = Corridor(seed, 12)
            terrain = Terrain(corridor)
            rng = np.random.default_rng(seed)
            xy = corridor.points[::3] + rng.normal(0, 0.4, corridor.points[::3].shape)
            expected_progress, expected_distance = corridor.project(xy)
            progress, distance = terrain.project(torch.tensor(xy, dtype=torch.float32))
            np.testing.assert_allclose(progress.numpy(), expected_progress, atol=2e-4)
            np.testing.assert_allclose(distance.numpy(), expected_distance, atol=2e-4)

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_reward_backward_and_contact_gate(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        corridor = Corridor(3, 0)
        terrain, geometry = Terrain(corridor), Geometry()
        state = torch.zeros(2, STATE)
        state[:, :2] = torch.tensor(corridor.spawn, dtype=torch.float32)
        state[:, 2] = 0.3
        state[:, 3:12] = torch.eye(3).reshape(1, 9)
        nxt = state.clone().requires_grad_()
        action = torch.zeros(2, 6, requires_grad=True)
        force = torch.zeros(2, CONTACT, 3)
        force[1, geometry.nontrack_indices[0], 2] = 100.0
        force.requires_grad_()
        result = reward(state, nxt, action, terrain, geometry, force)
        self.assertEqual(float(result.collision_cost[0]), 0.0)
        self.assertGreater(float(result.collision_cost[1]), 0.0)
        self.assertTrue(torch.isfinite(result.value).all())
        result.value.sum().backward()
        self.assertTrue(torch.isfinite(nxt.grad).all())
        self.assertTrue(torch.isfinite(force.grad).all())
        self.assertFalse(hasattr(result, "wall_force_cost"))

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_open_goal_reward(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        arena = OpenTerrain(7, 0)
        terrain, geometry = Terrain(arena), Geometry()
        state = torch.zeros(3, STATE)
        state[:, 2] = 0.3
        state[:, 3:12] = torch.eye(3).reshape(1, 9)
        nxt = state.clone()
        nxt[0, :2] = terrain.goal
        nxt[1, :2] = terrain.goal * 0.5
        nxt[2, :2] = 10
        action = torch.zeros(3, 6)
        force = torch.zeros(3, CONTACT, 3)
        result = reward(state, nxt, action, terrain, geometry, force)
        self.assertEqual(result.success.tolist(), [True, False, False])
        self.assertEqual(result.outside.tolist(), [False, False, True])
        self.assertGreater(float(result.value[0]), float(result.value[1]))
        self.assertTrue(torch.isfinite(result.value).all())



if __name__ == "__main__":
    unittest.main()
