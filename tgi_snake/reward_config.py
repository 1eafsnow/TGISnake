"""AME2-style goal reward and consecutive floor-contact termination."""
from dataclasses import asdict, dataclass
import math

REWARD_VERSION = "ame2_goal_floor_contact_v8"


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
    action_rate: float = 0.1
    power: float = 0.002
    joint_velocity: float = 0.002
    impact: float = 2.0
    impact_threshold: float = 150.0
    joint_limit: float = 100.0
    joint_limit_threshold: float = 2.95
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
