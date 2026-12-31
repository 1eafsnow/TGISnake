import unittest
import math
import numpy as np
from tgi_snake.control import (
    SCALE, JOINT_TORQUE_LIMIT, TRACK_SPEED_LIMIT, filter_action, joint_torque, track_step
)


class ControlTests(unittest.TestCase):
    def test_action_scale(self):
        self.assertEqual(SCALE, (20.0, math.pi / 2, math.pi / 2, math.pi / 2, math.pi / 2, 20.0))

    def test_named_joint_mapping_and_single_channel_commands(self):
        import xml.etree.ElementTree as ET
        from tgi_snake.model import JOINTS, SOURCE
        from tgi_snake.control import Q_TARGET_LIMIT
        self.assertEqual(JOINTS, ("front_joint1", "front_joint2", "back_joint1", "back_joint2"))
        tree = ET.parse(SOURCE)
        bodies = {body.get("name"): body for body in tree.findall(".//body")}
        for i, name in enumerate(("front_link", "front_track", "back_link", "back_track")):
            joint = bodies[name].find("joint")
            self.assertEqual(joint.get("name"), JOINTS[i])
            np.testing.assert_allclose(np.fromstring(joint.get("range"), sep=" "),
                                       [-Q_TARGET_LIMIT, Q_TARGET_LIMIT])
            np.testing.assert_allclose(np.fromstring(joint.get("axis"), sep=" "),
                                       [0, 0, 1 if i % 2 == 0 else -1])
        for channel in range(6):
            for sign in (-1., 1.):
                action = np.zeros((1, 6))
                action[0, channel] = sign
                filtered = filter_action(np, np.zeros_like(action), action)
                target = filtered * np.asarray(SCALE)
                expected = np.zeros(6)
                expected[channel] = sign * .15 * SCALE[channel]
                np.testing.assert_allclose(target[0], expected)
                torque, _ = joint_torque(np, target[:, 1:5], np.zeros((1, 4)),
                                         np.zeros((1, 4)), np.zeros((1, 4)), .001)
                np.testing.assert_array_equal(np.sign(torque[0]), np.sign(expected[1:5]))
                _, belt_torque = track_step(np, target[:, [0, 5]], np.zeros((1, 2)),
                                             np.zeros((1, 2)), .001)
                np.testing.assert_array_equal(np.sign(belt_torque[0]), np.sign(expected[[0, 5]]))

    def test_target_angle_clamp(self):
        target = np.array([math.pi, -math.pi])
        q = np.array([math.pi / 2, -math.pi / 2])
        torque, _ = joint_torque(np, target, q, np.zeros(2), np.zeros(2), 0.001)
        np.testing.assert_allclose(torque, 0)

    def test_integral_headroom_and_unwind(self):
        torque, integral = joint_torque(
            np, np.array([3.14, -3.14]), np.zeros(2), np.zeros(2), np.zeros(2), 0.001
        )
        np.testing.assert_allclose(torque, [60, -60])
        np.testing.assert_allclose(integral, [0, 0])
        torque, integral = joint_torque(
            np, np.array([0.1, -0.1]), np.zeros(2), np.zeros(2), np.array([44.995, -44.995]), 0.001
        )
        np.testing.assert_allclose(torque, [60, -60])
        np.testing.assert_allclose(integral, [45, -45])
        _, integral = joint_torque(
            np, np.array([-0.1, 0.1]), np.zeros(2), np.zeros(2), np.array([45, -45]), 0.001
        )
        np.testing.assert_allclose(integral, [44.99, -44.99])

    def test_track_power_and_passive_friction(self):
        omega, torque = track_step(np, np.array([20., -20.]), np.zeros(2), np.zeros(2), 0.001)
        np.testing.assert_allclose(torque, [120, -120])
        np.testing.assert_allclose(omega, [1.5, -1.5])
        omega, torque = track_step(np, np.zeros(2), np.zeros(2), np.array([0.4, -0.8]), 0.001)
        np.testing.assert_allclose(torque, [0, 0])
        np.testing.assert_allclose(omega, [0, -0.00375])
        omega, _ = track_step(np, np.array([20.]), np.array([20.]), np.array([100.]), 0.001)
        np.testing.assert_allclose(omega, [TRACK_SPEED_LIMIT])

    def test_zero_track_command_disables_immediately(self):
        actual = filter_action(np, np.ones((1, 6)), np.zeros((1, 6)))
        np.testing.assert_allclose(actual, [[0, 0.85, 0.85, 0.85, 0.85, 0]])

if __name__ == "__main__":
    unittest.main()
