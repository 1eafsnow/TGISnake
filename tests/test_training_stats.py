import unittest

from tgi_snake.replay_history import MapHistory
from tgi_snake.training_stats import TrainingStats, mean_or_none, format_mean

try:
    import torch
except ImportError:
    torch = None


class TrainingStatsTests(unittest.TestCase):
    def test_missing_updates_are_not_zero(self):
        self.assertIsNone(mean_or_none(0, 0))
        self.assertEqual(format_mean(None), "N/A")
        self.assertEqual(format_mean(mean_or_none(3, 2)), "1.500000")

    @unittest.skipIf(torch is None, "PyTorch is unavailable")
    def test_round_summary_and_reset(self):
        stats = TrainingStats(3, "cpu")
        history = MapHistory(50)
        terrain = object()
        context = dict(
            round_index=0, map_seed=42, length=10.0, bends=2,
            fixed_map=False, iteration=4, iterations=100, phase="actor_critic",
        )
        stats.record_step(
            torch.tensor([2., 1., -1.]),
            torch.tensor([True, True, True]),
            torch.tensor([True, False, False]),
            torch.tensor([True, False, False]),
            torch.tensor([True, False, False]),
            torch.tensor([1, 1, 1]),
        )
        history.append(0, 3, terrain)
        stats.record_step(
            torch.tensor([99., -8., 3.]),
            torch.tensor([False, True, True]),
            torch.tensor([False, True, False]),
            torch.tensor([False, True, True]),
            torch.tensor([False, False, False]),
            torch.tensor([1, 2, 2]),
        )
        history.append(0, 2, terrain)
        stats.record_world(torch.tensor(3.), torch.tensor(2.), torch.tensor(4.))
        stats.record_world(torch.tensor(5.), torch.tensor(4.), torch.tensor(4.))
        stats.record_actor(torch.tensor(-2.))
        stats.record_critic(torch.tensor(6.))
        report = stats.finish_round(history, **context)
        self.assertIn("success=1/3 (33.33%) | failure=1 | timeout=1", report)
        self.assertIn("step_mean=-0.600000 | episode_mean=-1.000000", report)
        self.assertEqual(stats.world_updates, 0)
        self.assertEqual(stats.episode_returns.tolist(), [0., 0., 0.])
        # Next round has no optimizer updates; previous losses must not leak.
        stats.record_step(
            torch.tensor([1., 1., 1.]),
            torch.tensor([True, True, True]),
            torch.tensor([True, True, True]),
            torch.tensor([True, True, True]),
            torch.tensor([True, True, True]),
            torch.tensor([1, 1, 1]),
        )
        history.append(1, 3, object())
        context["round_index"] = 1
        report = stats.finish_round(history, **context)
        self.assertIn("total_success=4/6 (66.67%)", report)
        self.assertNotIn("World model:", report)
        self.assertIn("mean_peak_distance_m=", report)


    @unittest.skipIf(torch is None, "PyTorch is unavailable")
    def test_nonterminal_contact_counts_once_and_success(self):
        from types import SimpleNamespace
        stats = TrainingStats(2, "cpu")
        history = MapHistory(10)
        terrain = object()
        active = torch.ones(2, dtype=torch.bool)
        no = torch.zeros_like(active)
        zero = torch.zeros(2)

        def record(base, track, done, success):
            outcome = SimpleNamespace(
                progress=zero, base_fall=torch.tensor(base), track_fall=torch.tensor(track),
                outside=no, unsafe=no, contact_timeout=no,
                contact_age=torch.ones(2, dtype=torch.long),
                pos_score=zero, heading_score=zero, face_score=zero,
                move_score=torch.full_like(zero, 0.5), stand_score=done.float(),
                speed_mps=zero, inside_goal=done, roll_cost=zero, lateral_cost=zero,
                action_rate=zero, power=zero, joint_velocity_cost=zero, impact=zero,
                joint_limit=zero, pitch_posture=zero, track_roll_cost=zero, steering_posture=zero,
            )
            stats.record_step(zero, active, done, done, success, torch.ones(2),
                              result=outcome, goal_station=3, progress_start=0)
            history.append(0, 2, terrain)

        record([True, False], [True, True], no, no)
        record([False, False], [True, False], active, active)
        report = stats.finish_round(
            history, round_index=0, map_seed=42, length=3, bends=0,
            fixed_map=False, iteration=0, iterations=10, phase="warmup",
        )
        self.assertIn("failure=0", report)
        self.assertIn("contact_timeout=0", report)


if __name__ == "__main__":
    unittest.main()
