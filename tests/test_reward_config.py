import unittest

import numpy as np

from tgi_snake.reward_config import RewardConfig, advance_contact, goal_scores, obstacle_count, impact_cost, joint_limit_cost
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

    def test_continuous_contact_for_exactly_ten_seconds(self):
        config = RewardConfig()
        self.assertEqual(config.fall_limit(0.02), 500)
        age = np.zeros(4, dtype=int)
        force = np.array([[3., 0., 0.], [0., 4., 0.], [0., 0., 5.], [0., 0., 0.]])
        for _ in range(499):
            age, base, track, timeout = advance_contact(np, force, age, config, 0.02)
            self.assertFalse(timeout.any())
        np.testing.assert_array_equal(age, [499, 499, 499, 0])
        np.testing.assert_array_equal(base, [True, False, False, False])
        np.testing.assert_array_equal(track, [False, True, True, False])
        # One clear step resets lane 1. Switching groups in lane 2 does not.
        force[1] = 0
        force[2] = [1., 0., 0.]
        age, _, _, timeout = advance_contact(np, force, age, config, 0.02)
        np.testing.assert_array_equal(timeout, [True, False, True, False])
        np.testing.assert_array_equal(age, [500, 0, 500, 0])
        age, _, _, timeout = advance_contact(np, np.zeros_like(force), age, config, 0.02)
        np.testing.assert_array_equal(age, [0, 0, 0, 0])
        self.assertFalse(timeout.any())

    def test_reference_goal_scores_and_windows(self):
        config = RewardConfig()
        n = 6
        distance = np.array([0., 0., 0., 3., 3., 3.])
        face = np.ones(n)
        head = np.array([1., 1., -1., 1., 1., 1.])
        speed = np.array([0., 0., 0., .5, .5, 1.5])
        moving_cos = np.array([0., 0., 0., 1., -1., 1.])
        remaining = np.array([4., 3., 1., 1., 1., 1.])
        pos, heading, move, stand, _ = goal_scores(
            np, distance, face, head, speed, moving_cos, np.zeros(n), np.ones(n),
            remaining, config
        )
        self.assertEqual(pos[0], 0.)
        self.assertAlmostEqual(pos[1], 0.25)
        self.assertEqual(heading[1], 0.)
        self.assertEqual(heading[2], 0.)
        self.assertGreater(move[3], 0.9)
        self.assertLess(move[4], 0.01)
        self.assertLess(move[5], 0.05)
        self.assertGreater(stand[0], 0.99)
        self.assertEqual(config.roll_velocity, 0.1)

    def test_impact_threshold_and_joint_limit(self):
        config = RewardConfig()
        self.assertAlmostEqual(config.joint_limit_threshold, np.pi / 2)
        magnitude = np.array([[150., 0., 20.], [200., 150., 250.]])
        np.testing.assert_allclose(impact_cost(np, magnitude, config), [0., 1.5])
        q = np.deg2rad([[90., -90., 0., 89.], [91., -92., 90., 0.]])
        np.testing.assert_allclose(joint_limit_cost(np, q, config),
                                   [0., np.deg2rad(1.) ** 2 + np.deg2rad(2.) ** 2], atol=1e-12)

    def test_goal_heading_seeded(self):
        a = OpenTerrain(7, 0)
        b = OpenTerrain(7, 0)
        self.assertEqual(a.goal_heading, b.goal_heading)
        self.assertNotEqual(a.goal_heading, OpenTerrain(8, 0).goal_heading)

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
    def test_reward_deadline_actual_contact_and_roll(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        terrain, geometry = Terrain(OpenTerrain(7, 0)), Geometry()
        s = torch.zeros(8, STATE)
        s[:, 2] = 0.3
        s[:, 3:12] = torch.eye(3).flatten()
        nxt = s.clone()
        nxt[0:2, :2] = terrain.goal
        # Inversion alone must not end the episode.
        nxt[2, 3:12] = torch.diag(torch.tensor([1., -1., -1.])).flatten()
        nxt[6, 15] = 2.
        nxt[7, :2] = 100.
        ground = torch.zeros(8, 3)
        ground[3:5, 1] = 3.
        age = torch.zeros(8, dtype=torch.long)
        age[3:6] = 499
        age[3] = 498
        remaining = torch.tensor([1., 0., 5., 5., 5., 5., 5., 5.])
        result = reward(s, nxt, torch.zeros(8, 6), terrain, geometry,
                        torch.zeros(8, CONTACT, 3), ground_force=ground,
                        contact_age=age, remaining_seconds=remaining)
        self.assertEqual(result.done.tolist(), [False, True, False, False, True, False, False, True])
        self.assertEqual(result.success.tolist(), [False, True, False, False, False, False, False, False])
        self.assertEqual(result.contact_age.tolist(), [0, 0, 0, 499, 500, 0, 0, 0])
        self.assertEqual(result.contact_timeout.tolist(), [False, False, False, False, True, False, False, False])
        self.assertAlmostEqual(float(result.roll_cost[6]), 4.0)
        self.assertAlmostEqual(float(result.value[5] - result.value[6]), 0.02 * (0.1 * 4 + 0.1 * float(result.track_roll_cost[6])), places=5)
        self.assertTrue(torch.isfinite(result.value).all())

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_pad_impacts_excluded_and_joint_limit(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        from tgi_snake.sim import GEOMS
        from tgi_snake.floor_contact import SHELL_GROUPS
        terrain, geometry = Terrain(OpenTerrain(7, 0)), Geometry()
        names = [geom.get("name") for _, geom in GEOMS]
        self.assertEqual({names[i] for i in geometry.shell_indices.tolist()}, set(SHELL_GROUPS))
        s = torch.zeros(4, STATE)
        s[:, 2] = 0.3
        s[:, 3:12] = torch.eye(3).flatten()
        nxt = s.clone()
        nxt[2, 18:22] = torch.deg2rad(torch.tensor([90., -90., 90., -90.]))
        nxt[3, 18:22] = torch.deg2rad(torch.tensor([91., -92., 90., 0.]))
        force = torch.zeros(4, CONTACT, 3)
        force[0, geometry.pad_indices, 2] = 1200.
        force[0, names.index("base_link_pad"), 2] = 1200.
        force[1, geometry.shell_indices[0], 2] = 200.
        result = reward(s, nxt, torch.zeros(4, 6), terrain, geometry, force,
                        ground_force=torch.zeros(4, 3), contact_age=torch.zeros(4, dtype=torch.long),
                        remaining_seconds=torch.full((4,), 3.))
        self.assertAlmostEqual(float(result.impact[0]), 0.)
        self.assertAlmostEqual(float(result.impact[1]), 0.5)
        self.assertAlmostEqual(float(result.joint_limit[2]), 0.)
        self.assertAlmostEqual(float(result.joint_limit[3]), np.deg2rad(1.) ** 2 + np.deg2rad(2.) ** 2, places=7)

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_reference_reward_backprop(self):
        from tgi_snake.learning import CONTACT, Geometry, Terrain, reward, STATE
        terrain, geometry = Terrain(OpenTerrain(7, 0)), Geometry()
        s = torch.zeros(2, STATE)
        s[:, 2] = 0.3
        s[:, 3:12] = torch.eye(3).flatten()
        nxt = s.clone().requires_grad_()
        force = torch.zeros(2, CONTACT, 3)
        force[1, geometry.shell_indices[0], 2] = 200.
        force.requires_grad_()
        result = reward(s, nxt, torch.zeros(2, 6), terrain, geometry, force,
                        ground_force=torch.zeros(2, 3),
                        contact_age=torch.zeros(2, dtype=torch.long),
                        remaining_seconds=torch.full((2,), 3.))
        self.assertAlmostEqual(float(result.impact[1]), 0.5)
        self.assertAlmostEqual(float(result.value[0] - result.value[1]), 0.02, places=5)
        result.value.sum().backward()
        self.assertTrue(torch.isfinite(nxt.grad).all())
        self.assertTrue(torch.isfinite(force.grad).all())



class PitchRegularizationTests(unittest.TestCase):
    def test_flat_pitch_weight_and_obstacle_relaxation(self):
        from tgi_snake.reward_config import pitch_terrain_weight, pitch_regularization
        cfg = RewardConfig()
        weight = pitch_terrain_weight(np, np.array([0., .025, .12]), cfg)
        np.testing.assert_allclose(weight, [1., 1., .06])
        angle = np.full((3, 2), np.pi / 4)
        zero = np.zeros_like(angle)
        costs = cfg.pitch_posture * pitch_regularization(angle, zero, weight, cfg)
        np.testing.assert_allclose(costs, [1., 1., .06])

    def test_motion_cost_and_zero_neutral(self):
        from tgi_snake.reward_config import pitch_regularization
        cfg = RewardConfig()
        angles = np.zeros((2, 2))
        velocities = np.array([[0., 0.], [5., -5.]])
        costs = cfg.pitch_posture * pitch_regularization(angles, velocities, np.ones(2), cfg)
        np.testing.assert_allclose(costs, [0., .6])


class SteeringRegularizationTests(unittest.TestCase):
    def test_adaptive_steering_weight(self):
        from tgi_snake.reward_config import steering_weight, steering_regularization
        cfg = RewardConfig()
        error = np.deg2rad([0, 10, 35, 60, 180, 0, 0])
        variation = np.array([0., 0., 0., 0., 0., .12, .025])
        weights = steering_weight(np, error, variation, cfg)
        np.testing.assert_allclose(weights, [1., 1., .575, .15, .15, .15, 1.])
        angle = np.tile([np.pi / 2, -np.pi / 2], (len(weights), 1))
        np.testing.assert_allclose(steering_regularization(angle, weights), weights)
        np.testing.assert_allclose(steering_regularization(np.zeros_like(angle), weights), 0.)

    def test_requested_angle_cost_before_gravity_or_motion(self):
        from tgi_snake.reward_config import pitch_regularization, steering_regularization
        cfg = RewardConfig()
        zero = np.zeros((2, 2))
        raw = np.array([[0., 0.], [1., -1.]])
        weight = np.ones(2)
        np.testing.assert_allclose(cfg.pitch_posture * pitch_regularization(zero, zero, weight, cfg, raw),
                                   [0., 2.])
        np.testing.assert_allclose(cfg.steering_posture * steering_regularization(zero, weight, cfg, raw),
                                   [0., 1.5])
        self.assertEqual(cfg.pitch_posture, 4.)
        self.assertEqual(cfg.steering_posture, 3.)

    def test_track_roll_cost_and_checkpoint_defaults(self):
        from tgi_snake.reward_config import track_roll_cost, saved_reward_config
        np.testing.assert_allclose(track_roll_cost(np.array([[0., 0.], [2., -2.], [1., 0.]])),
                                   [0., 8., 1.])
        old = saved_reward_config({"reward_config": {"pitch_posture": 2.0, "pitch_velocity_ratio": .15}})
        self.assertEqual(old["track_roll_velocity"], 0.)
        self.assertEqual(old["steering_posture"], 0.)
        self.assertEqual(old["pitch_velocity_ratio"], .15)
        self.assertEqual(old["joint_target_ratio"], 0.)
        cfg = RewardConfig()
        self.assertEqual(saved_reward_config({"reward_config": cfg.spec()}), cfg.spec())

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_reward_gradients_directly_reach_requested_joint_angles(self):
        from tgi_snake.learning import Geometry, Terrain, CONTACT, STATE, reward
        geometry = Geometry()
        terrain = Terrain(OpenTerrain(7, 0))
        s = torch.zeros(1, STATE)
        s[:, 2] = .3
        s[:, 3:12] = torch.eye(3).flatten()
        a = torch.tensor([[.2, .4, -.6, .5, -.3, .2]], requires_grad=True)
        result = reward(s, s, a, terrain, geometry, torch.zeros(1, CONTACT, 3),
                        ground_force=torch.zeros(1, 3), contact_age=torch.zeros(1, dtype=torch.long),
                        remaining_seconds=torch.full((1,), 5.))
        result.value.sum().backward()
        self.assertTrue((a.grad[0, 1:5] * a[0, 1:5] < 0).all())
        torch.testing.assert_close(a.grad[0, [0, 5]], torch.zeros(2))

    @unittest.skipIf(torch is None, "PyTorch unavailable")
    def test_articulated_local_axis_and_steering_gradient(self):
        from tgi_snake.learning import Geometry, Terrain, STATE, steering_posture_cost, mv, exp
        from tgi_snake.reward_config import track_roll_cost
        geometry = Geometry()
        terrain = Terrain(OpenTerrain(7, 0))
        q = torch.tensor([[.3, .5, -.4, -.7], [0., 0., 0., 0.]], requires_grad=True)
        dq = torch.tensor([[.5, -.3, .7, .2], [0., 0., 0., 0.]], requires_grad=True)
        w = torch.tensor([[.9, .1, -.7], [0., 0., 0.]], requires_grad=True)
        actual = geometry.track_roll_rates(q, dq, w)
        rotations = [torch.eye(3).expand(2, 3, 3)]
        angular = [w]
        for i, parent in enumerate(geometry.parents):
            before = rotations[parent] @ geometry.body_rot[i]
            axis = geometry.joint_axis[i]
            rotations.append(before @ exp(q[:, i:i+1] * axis))
            angular.append(angular[parent] + mv(before, axis) * dq[:, i:i+1])
        expected = torch.stack([(angular[i] * rotations[i][:, :, 0]).sum(-1)
                                for i in (2, 4)], -1)
        torch.testing.assert_close(actual, expected)
        s = torch.zeros(2, STATE)
        s[:, 3:12] = torch.eye(3).flatten()
        nxt = s.clone()
        nxt[:, 18:22] = q
        cost = steering_posture_cost(s, nxt, terrain, geometry, RewardConfig())
        self.assertGreater(float(cost[0]), 0.)
        self.assertEqual(float(cost[1]), 0.)
        cost.sum().backward(retain_graph=True)
        self.assertEqual(float(q.grad[:, [0, 2]].abs().sum()), 0.)
        self.assertGreater(float(q.grad[:, [1, 3]].abs().sum()), 0.)
        track_roll_cost(actual).sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(dq.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())


if __name__ == "__main__":
    unittest.main()
