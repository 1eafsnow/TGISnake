"""Deterministic, bounded and continuously interpolated preview commands."""
import numpy as np

from .control import Q_TARGET_LIMIT, TRACK_SPEED_LIMIT

JOINTS = [1, 2, 3, 4]
BELTS = [0, 5]
JOINT_SLEW_DEG = 90.0  # maximum commanded angle change per second
BELT_SLEW = 8.0  # maximum commanded speed change per second (rad/s²)


class SmoothRandomAction:
    """Draw independent keyframes, with zero endpoint slopes and no jumps."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.start = np.zeros(6, dtype=np.float32)
        self.target = self.start.copy()
        self.elapsed = 0.0
        self.duration = 0.0

    def step(self, dt, period, speed, joint_degrees, allow_reverse=False):
        if self.elapsed >= self.duration - 1e-9:
            self.start = self.target.copy()
            self.target = np.empty(6, dtype=np.float32)
            speed = np.clip(speed, 0, TRACK_SPEED_LIMIT)
            amplitude = np.clip(np.deg2rad(joint_degrees) / Q_TARGET_LIMIT, 0, 1)
            self.target[JOINTS] = self.rng.uniform(-amplitude, amplitude, 4)
            if allow_reverse:
                belts = self.rng.uniform(-speed, speed, 2)
            else:
                belts = self.rng.uniform(0.5 * speed, min(1.5 * speed, TRACK_SPEED_LIMIT), 2)
            self.target[BELTS] = belts / TRACK_SPEED_LIMIT
            # Cubic smoothstep has maximum slope 1.5. Extend transitions
            # for distant targets rather than violating the rate limits.
            difference = np.abs(self.target - self.start)
            joint_time = 1.5 * np.rad2deg(difference[JOINTS].max() * Q_TARGET_LIMIT) / JOINT_SLEW_DEG
            belt_time = 1.5 * difference[BELTS].max() * TRACK_SPEED_LIMIT / BELT_SLEW
            self.duration = max(float(period), float(dt), float(joint_time), float(belt_time))
            self.elapsed = 0.0
        self.elapsed = min(self.elapsed + dt, self.duration)
        u = self.elapsed / self.duration
        weight = u * u * (3.0 - 2.0 * u)
        return self.start + (self.target - self.start) * weight


class PreviewAlerts:
    """Keep brief events visible; timers advance only with simulated time."""

    def __init__(self, count, hold_seconds=0.6):
        self.hold_seconds = hold_seconds
        self.until = np.full(count, -np.inf)

    def reset(self):
        self.until.fill(-np.inf)

    def update(self, flags, sim_time):
        flags = np.asarray(flags, dtype=bool)
        self.until[flags] = sim_time + self.hold_seconds
        return self.until > sim_time
