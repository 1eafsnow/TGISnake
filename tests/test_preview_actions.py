import unittest

import numpy as np

from tgi_snake.control import Q_TARGET_LIMIT, TRACK_SPEED_LIMIT
from tgi_snake.preview_actions import (
    SmoothRandomAction, PreviewAlerts, JOINTS, BELTS, JOINT_SLEW_DEG, BELT_SLEW,
)


class PreviewActionTests(unittest.TestCase):
    def test_bound_and_rate_limits(self):
        generator = SmoothRandomAction(42)
        dt = 0.02
        previous = np.zeros(6)
        values = []
        # Deliberately request aggressive changes to exercise the rate limits.
        for _ in range(2500):
            action = generator.step(dt, 0.5, 20, 90, True)
            self.assertTrue(np.all(np.abs(action) <= 1.0 + 1e-6))
            delta = np.abs(action - previous)
            self.assertLessEqual(np.rad2deg(delta[JOINTS].max() * Q_TARGET_LIMIT) / dt,
                                 JOINT_SLEW_DEG + 0.002)
            self.assertLessEqual(delta[BELTS].max() * TRACK_SPEED_LIMIT / dt, BELT_SLEW + 0.002)
            previous = action
            values.append(action)
        values = np.array(values)
        self.assertTrue((values[:, BELTS] < 0).any())
        self.assertTrue((values[:, BELTS] > 0).any())

    def test_reproducibility_and_no_forward_reversal(self):
        a, b = SmoothRandomAction(9), SmoothRandomAction(9)
        for _ in range(500):
            x = a.step(0.02, 2.5, 6, 60)
            y = b.step(0.02, 2.5, 6, 60)
            np.testing.assert_array_equal(x, y)
            self.assertTrue(np.all(x[BELTS] >= 0))
            self.assertLessEqual(float(np.max(np.abs(x[JOINTS]))), 60 / 90 + 1e-6)

    def test_alert_hold_and_reset(self):
        alerts = PreviewAlerts(3)
        self.assertEqual(alerts.update([True, False, False], 1).tolist(), [True, False, False])
        self.assertEqual(alerts.update([False, True, False], 1.2).tolist(), [True, True, False])
        self.assertEqual(alerts.update([False, False, False], 1.61).tolist(), [False, True, False])
        alerts.reset()
        self.assertFalse(alerts.update([False, False, False], 0).any())
