import unittest
import numpy as np

from tgi_snake.terrain import OpenTerrain, curriculum_yaw
from tgi_snake.control import SCALE
from tgi_snake.training_stats import format_round_report

try:
    import torch
except ImportError:
    torch = None


class CurriculumTests(unittest.TestCase):
    def test_heading_curriculum_preserves_map_and_all_joint_limits(self):
        self.assertEqual(SCALE, (20., np.pi/2, np.pi/2, np.pi/2, np.pi/2, 20.))
        self.assertEqual(curriculum_yaw(0, 30, 180, 10000), 30)
        self.assertEqual(curriculum_yaw(5000, 30, 180, 10000), 105)
        self.assertEqual(curriculum_yaw(10001, 30, 180, 10000), 180)
        for seed in range(12):
            easy = OpenTerrain(seed, 3, spawn_yaw_deg=30)
            full = OpenTerrain(seed, 3, spawn_yaw_deg=180)
            bearing = np.arctan2(easy.goal[1], easy.goal[0])
            offset = (easy.spawn_heading - bearing + np.pi) % (2*np.pi) - np.pi
            self.assertLessEqual(abs(np.rad2deg(offset)), 30 + 1e-7)
            np.testing.assert_array_equal(easy.goal, full.goal)
            self.assertEqual(easy.goal_heading, full.goal_heading)
            for a, b in zip(easy.obstacles, full.obstacles):
                np.testing.assert_array_equal(a.xy, b.xy)

    def test_compact_report(self):
        report = format_round_report(dict(round_index=1, iteration=50, iterations=100,
            phase="actor_critic", map_seed=5, episodes=8, successes=4, total_episodes=16,
            total_successes=6, failures=2, timeouts=2, step_reward=0.15,
            episode_reward=3.0, round_seconds=5.2, mean_peak_progress=0.8,
            mean_peak_distance_m=4.8, mean_travel_m=6, mean_final_goal_distance_m=1))
        self.assertIn("success=4/8 (50.00%)", report)
        self.assertIn("mean_peak_progress=0.800000", report)
        self.assertIn("step_mean=0.150000", report)
        self.assertNotIn("World model:", report)
        self.assertEqual(len(report.splitlines()), 6)


@unittest.skipIf(torch is None, "PyTorch unavailable")
class LearningUpgradeTests(unittest.TestCase):
    def test_running_norm_and_ema(self):
        import copy
        from tgi_snake.learning import Actor, RunningNorm, OBS, update_ema
        norm = RunningNorm(2)
        norm.update(torch.tensor([[1., 2.], [3., 4.]]))
        norm.update(torch.tensor([[5., 6.], [7., 8.]]))
        torch.testing.assert_close(norm.mean, torch.tensor([4., 5.]))
        torch.testing.assert_close(norm.var, torch.tensor([5., 5.]))
        actor = Actor()
        ema = copy.deepcopy(actor)
        value = torch.randn(32, OBS)
        self.assertLess(float(actor(value).abs().max()), .1)
        actor.norm.update(value)
        before = ema.net[-1].bias.clone()
        with torch.no_grad():
            actor.net[-1].bias.add_(1)
        update_ema(ema, actor, .995)
        torch.testing.assert_close(ema.net[-1].bias, before + .005)
        torch.testing.assert_close(ema.norm.mean, actor.norm.mean)
        torch.testing.assert_close(ema.norm.var, actor.norm.var)

    def test_replay_links_never_cross_lanes_or_terminal_or_map(self):
        from tgi_snake.train import Replay
        from tgi_snake.learning import STATE, CONTACT
        from tgi_snake.floor_contact import GROUND_GROUPS
        replay = Replay(9, "cpu")
        terrain = object()
        for t in range(6):
            state = torch.zeros(3, STATE)
            state[:, 0] = torch.arange(3)
            state[:, 1] = t
            next_state = state.clone()
            next_state[:, 1] += 1
            done = torch.tensor([False, t == 2, False])
            active = torch.tensor([0, 1, 2] if t <= 2 else [0, 2])
            replay.push(state, torch.zeros(3, 6), next_state, torch.zeros(3, CONTACT, 3),
                        torch.zeros(3, GROUND_GROUPS), torch.ones(3),
                        torch.zeros(3, dtype=torch.long), done, active, 0, terrain)
        states, _, _, _, _, _, _, mask, _ = replay.sample_sequence(64, 5)
        for t in range(1, len(mask)):
            valid = mask[t]
            self.assertTrue(torch.equal(states[t, valid, 0], states[t-1, valid, 0]))
            self.assertTrue(torch.equal(states[t, valid, 1], states[t-1, valid, 1]+1))
            self.assertFalse(bool((mask[t] & ~mask[t-1]).any()))
        # New map and explicit terminal transitions cannot link to old lanes.
        new_map = object()
        state = torch.zeros(3, STATE)
        replay.push(state, torch.zeros(3, 6), state, torch.zeros(3, CONTACT, 3),
                    torch.zeros(3, GROUND_GROUPS), torch.ones(3),
                    torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.bool),
                    torch.arange(3), 1, new_map)
        self.assertTrue((replay.next_id[(torch.arange(3) + replay.history.total - 3) % replay.size] == -1).all())

    def test_pitch_penalty_and_world_gradient(self):
        from tgi_snake.learning import (WorldModel, Geometry, Terrain, state_delta,
                                        pitch_posture_cost, DYN, STATE)
        from tgi_snake.reward_config import RewardConfig
        terrain, geometry = Terrain(OpenTerrain(2, 0)), Geometry()
        state = torch.zeros(2, STATE)
        state[:, 2] = .3
        state[:, 3:12] = torch.eye(3).flatten()
        changed = state.clone()
        changed[1, 18] = .7
        cost = pitch_posture_cost(state, changed, terrain, geometry, RewardConfig())
        self.assertEqual(float(cost[0]), 0.)
        self.assertGreater(float(cost[1]), 0.)
        model = WorldModel()
        action = torch.zeros(2, 6, requires_grad=True)
        pred, force, ground = model(state, action, terrain, geometry)
        self.assertEqual(pred.shape, state.shape)
        self.assertEqual(state_delta(state, pred).shape[-1], DYN)
        self.assertTrue(torch.isfinite(pred).all())
        (state_delta(state, pred).square().mean() + force.square().mean() + ground.square().mean()).backward()
        self.assertTrue(torch.isfinite(action.grad).all())


if __name__ == "__main__":
    unittest.main()
