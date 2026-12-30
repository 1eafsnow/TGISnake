"""Controller defaults synchronized with the supplied pd_mujoco.py.

The functions accept NumPy or PyTorch arrays through their array namespace.
All control calculations in the Newton simulator run on the GPU.
"""

import math

POSITION_KP = 10.0
VELOCITY_KP = 15.0
VELOCITY_KI = 10.0
JOINT_SPEED_LIMIT = 5.0
JOINT_TORQUE_LIMIT = 60.0
Q_TARGET_LIMIT = math.pi / 2

TRACK_KP = 20.0
TRACK_INERTIA = 0.08
TRACK_DAMPING = 0.20
TRACK_PASSIVE_FRICTION = 0.5
TRACK_RADIUS = 0.075
TRACK_TORQUE_LIMIT = 120.0
TRACK_SPEED_LIMIT = 20.0

SCALE = (
    TRACK_SPEED_LIMIT,
    Q_TARGET_LIMIT,
    Q_TARGET_LIMIT,
    Q_TARGET_LIMIT,
    Q_TARGET_LIMIT,
    TRACK_SPEED_LIMIT,
)
CONTROL_VERSION = "pd_mujoco_joint90_v3"


def filter_action(xp, previous, action):
    """Retain policy smoothing, with immediate exact-zero belt commands."""
    action = xp.clip(action, -1.0, 1.0)
    filtered = previous + xp.clip(0.15 * (action - previous), -0.16, 0.16)
    for index in (0, 5):
        filtered[..., index] = xp.where(
            action[..., index] == 0.0, 0.0, filtered[..., index]
        )
    return filtered


def joint_torque(xp, target, q, dq, integral_torque, dt):
    """Cascaded position P and velocity PI, exactly bounded in Nm."""
    q_target = xp.clip(target, -Q_TARGET_LIMIT, Q_TARGET_LIMIT)
    rate = xp.clip(
        POSITION_KP * (q_target - q), -JOINT_SPEED_LIMIT, JOINT_SPEED_LIMIT
    )
    error = rate - dq
    proportional = VELOCITY_KP * error
    integral_torque = xp.clip(integral_torque, -JOINT_TORQUE_LIMIT, JOINT_TORQUE_LIMIT)
    unsaturated = proportional + integral_torque
    increment = VELOCITY_KI * error * dt
    increment = xp.where(
        increment >= 0.0,
        xp.minimum(increment, xp.clip(JOINT_TORQUE_LIMIT - unsaturated, 0.0, None)),
        xp.maximum(increment, xp.clip(-JOINT_TORQUE_LIMIT - unsaturated, None, 0.0)),
    )
    integral_torque = xp.clip(
        integral_torque + increment, -JOINT_TORQUE_LIMIT, JOINT_TORQUE_LIMIT
    )
    if VELOCITY_KI == 0.0:
        integral_torque = integral_torque * 0.0
    torque = xp.clip(
        proportional + integral_torque, -JOINT_TORQUE_LIMIT, JOINT_TORQUE_LIMIT
    )
    return torque, integral_torque


def track_step(xp, target, omega, load_torque, dt):
    """Velocity P and unpowered-only mechanical Coulomb/static friction."""
    target = xp.clip(target, -TRACK_SPEED_LIMIT, TRACK_SPEED_LIMIT)
    enabled = target != 0.0
    motor_torque = xp.clip(
        TRACK_KP * (target - omega), -TRACK_TORQUE_LIMIT, TRACK_TORQUE_LIMIT
    )
    motor_torque = xp.where(enabled, motor_torque, 0.0)
    acceleration = (motor_torque + load_torque - TRACK_DAMPING * omega) / TRACK_INERTIA
    next_omega = omega + dt * acceleration
    friction_delta = dt * TRACK_PASSIVE_FRICTION / TRACK_INERTIA
    passive = xp.sign(next_omega) * xp.clip(xp.abs(next_omega) - friction_delta, 0.0, None)
    next_omega = xp.where(enabled, next_omega, passive)
    return xp.clip(next_omega, -TRACK_SPEED_LIMIT, TRACK_SPEED_LIMIT), motor_torque
