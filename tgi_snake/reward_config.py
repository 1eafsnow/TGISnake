"""AME2-style goal reward and consecutive floor-contact termination."""
from dataclasses import asdict, dataclass
import math
from .control import Q_TARGET_LIMIT, JOINT_SPEED_LIMIT

REWARD_VERSION = "ame2_goal_joint_neutral_v13"


@dataclass(frozen=True)
class RewardConfig:
    goal_radius: float = 0.5
    goal_position: float = 100.0
    goal_heading: float = 30.0
    move: float = 5.0
    stand: float = 5.0
    face: float = 2.0
    lateral_velocity: float = 0.5
    roll_velocity: float = 0.1
    track_roll_velocity: float = 0.1
    steering_posture: float = 3.0
    steering_turn_floor: float = 0.15
    steering_straight_deg: float = 10.0
    steering_turn_deg: float = 60.0
    action_rate: float = 0.1
    power: float = 0.002
    joint_velocity: float = 0.002
    pitch_posture: float = 4.0
    pitch_velocity_ratio: float = 0.15
    joint_target_ratio: float = 0.5
    pitch_obstacle_floor: float = 0.06
    pitch_flat_height: float = 0.025
    pitch_rough_height: float = 0.12
    impact: float = 2.0
    impact_threshold: float = 150.0
    joint_limit: float = 100.0
    joint_limit_threshold: float = Q_TARGET_LIMIT
    unsafe: float = 500.0
    fall_seconds: float = 10.0
    ground_contact_threshold: float = 0.0

    def spec(self):
        return asdict(self)

    def fall_limit(self, dt):
        return max(1, math.ceil(self.fall_seconds / dt))


def obstacle_count(mode, count):
    if mode not in ("open", "obstacles", "corridor"):
        raise ValueError("Unknown terrain mode")
    if count < 0:
        raise ValueError("Obstacle count must be nonnegative")
    return 0 if mode == "corridor" else count


def advance_contact(xp, forces, age, config, dt):
    """Only actual shell-floor forces count; one clear step resets the timer."""
    touched = forces > config.ground_contact_threshold
    base = touched[..., 0]
    track = touched[..., 1:].any(-1)
    age = xp.where(base | track, age + 1, 0)
    limit = config.fall_limit(dt)
    return xp.clip(age, 0, limit), base, track, age >= limit


def goal_scores(xp, distance, face, head, speed, moving_cos, angular_sq, up, remaining, config):
    """Reference AME2 goal terms, with time measured in seconds."""
    def sigmoid(x):
        return 1.0 / (1.0 + xp.exp(-xp.clip(x, -60.0, 60.0)))

    near = sigmoid((config.goal_radius - distance) / 0.06)
    pos = (remaining < 4.0) / (4.0 * (1.0 + 0.25 * distance ** 2))
    heading = (remaining < 2.0) * near * (1.0 + head) / 4.0
    moving = (sigmoid((moving_cos - 0.5) / 0.08)
              * sigmoid((speed - 0.15) / 0.05)
              * sigmoid((1.2 - speed) / 0.08))
    move = near + (1.0 - near) * moving
    stand = near * xp.exp(-2.0 * speed ** 2 - 0.15 * angular_sq - 0.25 * (1.0 - up) ** 2)
    return pos, heading, move, stand, (1.0 - near) * face


def impact_cost(xp, shell_force_magnitude, config):
    """Only collision shell forces are supplied, never pad forces."""
    return xp.clip(shell_force_magnitude - config.impact_threshold, 0.0, None).sum(-1) / 100.0


def joint_limit_cost(xp, joint_angles, config):
    return (xp.clip(xp.abs(joint_angles) - config.joint_limit_threshold, 0.0, None) ** 2).sum(-1)


def pitch_terrain_weight(xp, variation, config):
    """Keep strong posture regularization on flat terrain, relax on obstacles."""
    rough = xp.clip((variation - config.pitch_flat_height)
                    / (config.pitch_rough_height - config.pitch_flat_height), 0.0, 1.0)
    return 1.0 - (1.0 - config.pitch_obstacle_floor) * rough


def pitch_regularization(angles, velocities, weight, config, target=None):
    """Normalized angle and movement costs for the two pitch joints only."""
    pose = ((angles / Q_TARGET_LIMIT) ** 2).mean(-1)
    motion = ((velocities / JOINT_SPEED_LIMIT) ** 2).mean(-1)
    if target is not None:
        pose = pose + config.joint_target_ratio * (target ** 2).mean(-1)
    return weight * (pose + config.pitch_velocity_ratio * motion)


def saved_reward_config(checkpoint):
    """Evaluate old checkpoints with their original objective."""
    saved = dict(checkpoint.get("reward_config", {}))
    saved.setdefault("pitch_posture", 2.0)
    saved.setdefault("pitch_velocity_ratio", 0.0)
    saved.setdefault("track_roll_velocity", 0.0)
    saved.setdefault("steering_posture", 0.0)
    saved.setdefault("joint_target_ratio", 0.0)
    return saved


def steering_weight(xp, heading_error, variation, config):
    """Relax centering when a turn or obstacle negotiation is needed."""
    turn = xp.clip((heading_error - math.radians(config.steering_straight_deg))
                   / math.radians(config.steering_turn_deg - config.steering_straight_deg), 0.0, 1.0)
    rough = xp.clip((variation - config.pitch_flat_height)
                    / (config.pitch_rough_height - config.pitch_flat_height), 0.0, 1.0)
    return 1.0 - (1.0 - config.steering_turn_floor) * xp.maximum(turn, rough)


def steering_regularization(angles, weight, config=None, target=None):
    pose = ((angles / Q_TARGET_LIMIT) ** 2).mean(-1)
    if target is not None:
        pose = pose + config.joint_target_ratio * (target ** 2).mean(-1)
    return weight * pose


def track_roll_cost(local_roll_rates):
    """Sum the squared longitudinal angular velocities of both track bodies."""
    return (local_roll_rates ** 2).sum(-1)
