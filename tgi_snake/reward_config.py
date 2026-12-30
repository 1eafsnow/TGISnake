"""Reward scales (per 20 ms control step) and task selection."""
from dataclasses import asdict, dataclass
import math

REWARD_VERSION = "open_goal_ground_contact_posture_motion_v7"


@dataclass(frozen=True)
class RewardConfig:
    progress: float = 8.0
    success: float = 15.0
    failure: float = 8.0
    time: float = 0.015
    goal_proximity: float = 1.0  # per second, inverse squared distance
    goal_facing: float = 0.5  # per second, facing goal when far
    goal_radius: float = 0.5
    move_reward: float = 0.75  # per second
    move_speed_min: float = 0.15  # m/s
    move_speed_max: float = 1.20  # m/s
    move_direction_cos: float = 0.5
    settle_reward: float = 1.0  # per second
    settle_seconds: float = 0.5
    settle_linear_speed: float = 0.10  # m/s, full base velocity
    settle_angular_speed: float = 0.35  # rad/s, full base angular velocity
    settle_joint_speed: float = 0.35  # rad/s, each joint
    settle_belt_speed: float = 0.10  # m/s, each belt
    action: float = 0.01
    smoothness: float = 0.015
    pitch_change: float = 0.12  # extra action-rate penalty on the two pitch joints
    pitch_neutral: float = 0.05  # discourage holding a bent posture on flat ground
    base_height: float = 0.08
    base_height_target: float = 0.12  # m above local ground, including pad clearance
    base_height_scale: float = 0.10  # m
    roughness_start: float = 0.03  # m of local terrain height variation
    roughness_full: float = 0.10
    roughness_min_weight: float = 0.25

    ground_contact: float = 0.03  # per shell group per control step
    ground_contact_scale: float = 5.0  # N at full penalty
    ground_contact_threshold: float = 0.0  # any positive measured shell-floor force
    nontrack_contact: float = 0.08
    contact_force_scale: float = 100.0
    contact_force_deadband: float = 5.0
    joint_effort: float = 0.025
    belt_slip: float = 0.08
    slip_contact_scale: float = 20.0
    stall_penalty: float = 5.0
    stall_seconds: float = 20.0
    stall_distance: float = 0.10

    def spec(self):
        return asdict(self)

    def settle_limit(self, dt):
        return max(1, math.ceil(self.settle_seconds / dt))

    def stall_limit(self, dt):
        return max(1, math.ceil(self.stall_seconds / dt))


def obstacle_count(mode, count):
    if mode not in ("open", "obstacles", "corridor"):
        raise ValueError("Unknown terrain mode")
    if count < 0:
        raise ValueError("Obstacle count must be nonnegative")
    return 0 if mode == "corridor" else count


def advance_stall(torch, progress, reference, age, terminal, config, dt):
    """Reward meaningful new forward progress, not oscillation near a wall."""
    advanced = progress >= reference + config.stall_distance
    reference = torch.where(advanced, progress, reference)
    age = torch.where(advanced, 0, age + 1)
    stuck = (age >= config.stall_limit(dt)) & ~terminal
    return reference, age, stuck


def ground_contact_cost(xp, forces, config):
    """Continuous force penalty and separate diagnostic contact flags."""
    positive = xp.clip(forces, 0.0, None)
    cost = xp.clip(positive / config.ground_contact_scale, 0.0, 1.0).sum(-1)
    touched = positive > config.ground_contact_threshold
    return cost, touched[..., 0], touched[..., 1:].any(-1)


def posture_costs(xp, pitch_action_delta, pitch_angles, base_height, nearby_height, config, joint_limit):
    """Flat-ground posture penalties with reduced weights over uneven terrain.

    pitch_action_delta is normalized, pitch_angles in radians, and all heights
    in metres. Penalize excessive clearance only (never reward sinking).
    """
    relief = xp.clip((nearby_height - config.roughness_start)
                     / (config.roughness_full - config.roughness_start), 0.0, 1.0)
    flat_weight = 1.0 - (1.0 - config.roughness_min_weight) * relief
    change = (pitch_action_delta ** 2).mean(-1)
    neutral = ((pitch_angles / joint_limit) ** 2).mean(-1)
    excess = xp.clip((base_height - config.base_height_target) / config.base_height_scale, 0.0, 2.0)
    return flat_weight * change, flat_weight * neutral, flat_weight * excess ** 2


def motion_rewards(xp, velocity, angular_velocity, joint_velocity, belt_velocity,
                   direction, distance, radius, config):
    """Smooth goal-directed speed and near-goal settling scores in [0, 1].

    All velocities are physical units (belt surface m/s). Use squared norms
    for the settling score, and finite gradients even at zero base velocity.
    """
    def sigmoid(x):
        return 1.0 / (1.0 + xp.exp(-xp.clip(x, -60.0, 60.0)))

    xy = velocity[..., :2]
    speed = xp.sqrt((xy ** 2).sum(-1) + 1e-8)
    direction_norm = xp.sqrt((direction ** 2).sum(-1) + 1e-8)
    cosine = (xy * direction).sum(-1) / (speed * direction_norm)
    near = sigmoid((radius - distance) / 0.06)
    moving = (1.0 - near) * sigmoid((cosine - config.move_direction_cos) / 0.08)
    moving = moving * sigmoid((speed - config.move_speed_min) / 0.05)
    moving = moving * sigmoid((config.move_speed_max - speed) / 0.08)
    linear_sq = (velocity ** 2).sum(-1)
    angular_sq = (angular_velocity ** 2).sum(-1)
    joint_sq = (joint_velocity ** 2).mean(-1)
    belt_sq = (belt_velocity ** 2).mean(-1)
    # Wider smooth scales than the actual success thresholds supply a
    # useful braking gradient while approaching the target.
    settling = near * xp.exp(
        -linear_sq / (2 * config.settle_linear_speed) ** 2
        -angular_sq / (2 * config.settle_angular_speed) ** 2
        -joint_sq / (2 * config.settle_joint_speed) ** 2
        -belt_sq / (2 * config.settle_belt_speed) ** 2
    )
    stopped = ((linear_sq <= config.settle_linear_speed ** 2)
               & (angular_sq <= config.settle_angular_speed ** 2)
               & ((joint_velocity ** 2 <= config.settle_joint_speed ** 2).all(-1))
               & ((belt_velocity ** 2 <= config.settle_belt_speed ** 2).all(-1)))
    return moving, settling, stopped


def advance_settle(xp, inside_goal, stopped, age, config, dt):
    """Require continuous settled steps; leaving or moving resets the hold."""
    next_age = xp.where(inside_goal & stopped, age + 1, 0)
    limit = config.settle_limit(dt)
    success = (next_age >= limit) & (age < limit)
    return xp.clip(next_age, 0, limit), success
