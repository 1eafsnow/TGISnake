"""Reward scales (per 20 ms control step) and task selection."""
from dataclasses import asdict, dataclass
import math

REWARD_VERSION = "corridor_v3_wall_force"
WALL_LABEL_SCALE = 100.0
WALL_LOSS_WEIGHT = 0.25


@dataclass(frozen=True)
class RewardConfig:
    progress: float = 8.0
    success: float = 15.0
    failure: float = 8.0
    time: float = 0.015
    wall: float = 1.8
    wall_force: float = 0.12
    wall_force_deadband: float = 5.0
    wall_force_scale: float = 100.0
    wall_force_max_cost: float = 3.0
    action: float = 0.01
    smoothness: float = 0.015
    track_roll: float = 0.03
    track_fall_degrees: float = 75.0
    nontrack_contact: float = 0.08
    contact_force_scale: float = 100.0
    contact_force_deadband: float = 5.0
    joint_effort: float = 0.025
    belt_slip: float = 0.08
    slip_contact_scale: float = 20.0
    stall_penalty: float = 5.0
    stall_seconds: float = 10.0
    stall_distance: float = 0.10

    def spec(self):
        return asdict(self)

    def stall_limit(self, dt):
        return max(1, math.ceil(self.stall_seconds / dt))


def obstacle_count(mode, count):
    if mode not in ("obstacles", "corridor"):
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
