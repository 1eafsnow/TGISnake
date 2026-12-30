import unittest
import numpy as np

from tgi_snake.reward_config import RewardConfig, obstacle_count, advance_stall, ground_contact_cost, posture_costs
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

    def test_ground_contact_cost(self):
        config = RewardConfig()
        cost, base, track = ground_contact_cost(
            np, np.array([[0., 0., 0.], [10., 0., 0.],
                          [0., 2.5, 5.], [-1., -1., -1.]]), config
        )
        np.testing.assert_allclose(cost, [0, 1, 1.5, 0])
        self.assertEqual(base.tolist(), [False, True, False, False])
        self.assertEqual(track.tolist(), [False, False, True, False])

    def test_default_stall_and_posture_weights(self):
        config = RewardConfig()
        self.assertEqual(config.stall_seconds, 20.0)
        self.assertEqual(config.stall_limit(0.02), 1000)
        delta = np.array([[0.5, -0.5]] * 4)
        pitch = np.array([[np.pi / 4, -np.pi / 4]] * 4)
        heights = np.array([0.10, 0.22, 0.22, 0.05])
        roughness = np.array([0., 0., 0.1, 0.])
        change, neutral, cost = posture_costs(np, delta, pitch, heights, roughness, config, np.pi / 2)
        np.testing.assert_allclose(change, [0.25, 0.25, 0.0625, 0.25])
        np.testing.assert_allclose(neutral, [0.25, 0.25, 0.0625, 0.25])
        np.testing.assert_allclose(cost, [0., 1., 0.25, 0.], atol=1e-7)
        self.assertGreater(config.pitch_change, config.smoothness)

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
        result = reward(state, nxt, action, terrain, geometry, force, ground_force=torch.zeros(len(state), 3))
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
        result = reward(state, nxt, action, terrain, geometry, force, ground_force=torch.zeros(len(state), 3))
        self.assertEqual(result.success.tolist(), [True, False, False])
        self.assertEqual(result.outside.tolist(), [False, False, True])
        self.assertGreater(float(result.value[0]), float(result.value[1]))
        self.assertTrue(torch.isfinite(result.value).all())


    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_ground_contact_nonterminal_and_angle_independent(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        arena = OpenTerrain(7, 0)
        terrain, geometry = Terrain(arena), Geometry()
        state = torch.zeros(4, STATE)
        state[:, 2] = 0.3
        state[:, 3:12] = torch.eye(3).reshape(1, 9)
        nxt = state.clone()
        # No floor contact: inverted pose is not a terminal or a ground contact.
        nxt[1, 3:12] = torch.diag(torch.tensor([1., -1., -1.])).flatten()
        nxt[3, :2] = terrain.goal
        ground = torch.tensor([[0., 0., 0.], [0., 0., 0.], [10., 5., 0.], [0., 0., 5.]])
        result = reward(state, nxt, torch.zeros(4, 6), terrain, geometry,
                        torch.zeros(4, CONTACT, 3), ground_force=ground)
        self.assertEqual(result.base_fall.tolist(), [False, False, True, False])
        self.assertEqual(result.track_fall.tolist(), [False, False, True, True])
        self.assertEqual(result.done.tolist(), [False, False, False, True])
        self.assertEqual(result.success.tolist(), [False, False, False, True])
        self.assertAlmostEqual(float(result.value[0] - result.value[2]), 0.06, places=5)


    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_pitch_indices_and_base_clearance(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        arena = OpenTerrain(7, 0)
        terrain, geometry = Terrain(arena), Geometry()
        self.assertEqual(geometry.pitch_joint_indices.tolist(), [0, 2])
        s = torch.zeros(3, STATE)
        s[:, 2] = 0.12
        s[:, 3:12] = torch.eye(3).flatten()
        nxt = s.clone()
        nxt[2, 2] = 0.22
        nxt[0, 18] = 0.5
        nxt[1, 19] = 0.5
        action = torch.zeros(3, 6)
        action[0, 1] = 0.5
        action[1, 2] = 0.5
        result = reward(s, nxt, action, terrain, geometry,
                        torch.zeros(3, CONTACT, 3), ground_force=torch.zeros(3, 3))
        self.assertGreater(float(result.pitch_change_cost[0]), 0)
        self.assertEqual(float(result.pitch_change_cost[1]), 0)
        self.assertGreater(float(result.pitch_neutral_cost[0]), 0)
        self.assertEqual(float(result.pitch_neutral_cost[1]), 0)
        self.assertAlmostEqual(float(result.base_height_cost[2]), 1.0, places=5)
        self.assertEqual(float(result.base_height_cost[0]), 0.0)



if __name__ == "__main__":
    unittest.main()
