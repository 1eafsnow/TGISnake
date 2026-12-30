"""Seeded open navigation arenas and legacy one-metre corridors."""
from dataclasses import dataclass
import numpy as np

WIDTH = 1.0
WALL_HEIGHT = 1.0
WALL_THICKNESS = 0.10
RESOLUTION = 0.04
DEFAULT_OBSTACLES = 20
DEFAULT_ARENA_SIZE = 24.0
DEFAULT_GOAL_MIN_DISTANCE = 3.0
DEFAULT_GOAL_MAX_DISTANCE = 10.0


def episode_seed(base_seed, round_index):
    """Stable, independent map stream; no mutable RNG state needed on resume."""
    if base_seed < 0 or round_index < 0:
        raise ValueError("Seed and round index must be nonnegative")
    return int(np.random.SeedSequence([base_seed, round_index]).generate_state(1)[0])


@dataclass
class Box:
    name: str
    xy: np.ndarray
    half: tuple
    yaw: float
    height: float

    def contains(self, xy, margin=0.0):
        d = xy - self.xy
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return (np.abs(d[..., 0]*c+d[..., 1]*s) <= self.half[0]+margin) & (
            np.abs(-d[..., 0]*s+d[..., 1]*c) <= self.half[1]+margin)


class Corridor:
    is_open = False
    progress_start = 1.15
    spawn_heading = 0.0
    def __init__(self, seed=42, obstacles=DEFAULT_OBSTACLES, radius=1.5):
        if radius < 1.0:
            raise ValueError("Bend radius must be at least 1 m")
        rng = np.random.default_rng(seed)
        self.seed = seed
        if obstacles < 0:
            raise ValueError("Obstacle count must be nonnegative")
        # Random number and direction of bends. Headings stay within +/-45
        # degrees, keeping the centerline monotonic in X and turns <=90.
        headings = [0.0]
        count = int(rng.integers(4, 8))
        for i in range(count):
            while True:
                candidate = float(rng.uniform(-45, 45))
                if abs(candidate - headings[-1]) >= 12 and (
                    i < count - 1 or abs(candidate) >= 12
                ):
                    headings.append(candidate)
                    break
        headings.append(0.0)
        self.headings = np.deg2rad(headings)
        lengths = rng.uniform(2.4, 4.0, len(headings))
        lengths[[0, -1]] = rng.uniform(3.5, 4.0, 2)
        arc_length = radius * np.abs(np.diff(self.headings)).sum()
        minimum = 6.2 + 1.3 * (obstacles + 1)
        if lengths.sum() + arc_length < minimum:
            lengths[1:-1] += (minimum - lengths.sum() - arc_length) / count
        pts, angles, stations = [np.zeros(2)], [0.0], [0.0]

        def add_segment(length, start, end):
            n = max(1, int(np.ceil(length / 0.12)))
            ds = length/n
            for i in range(n):
                a, b = start+(end-start)*i/n, start+(end-start)*(i+1)/n
                if abs(b-a) < 1e-10:
                    increment = ds*np.array([np.cos(a), np.sin(a)])
                else:
                    r = ds/(b-a)
                    increment = r*np.array([np.sin(b)-np.sin(a), np.cos(a)-np.cos(b)])
                pts.append(pts[-1]+increment)
                angles.append(b)
                stations.append(stations[-1]+ds)

        for i, angle in enumerate(self.headings):
            add_segment(lengths[i], angle, angle)
            if i+1 < len(self.headings):
                nxt = self.headings[i+1]
                add_segment(radius*abs(nxt-angle), angle, nxt)
        self.points = np.asarray(pts)
        self.angles = np.asarray(angles)
        self.stations = np.asarray(stations)
        self.length = float(stations[-1])
        self.spawn = self.at(1.15)[0]
        self.goal = self.at(self.length-1.15)[0]
        self.goal_station = self.length-1.15
        self.goal_heading = float(self.headings[-1])
        self.walls = []
        normals = np.stack((-np.sin(self.angles), np.cos(self.angles)), axis=-1)
        for side in (-1, 1):
            # The inside face follows the half-width offset; 12 cm chords
            # approximate circular arcs with sub-mm to mm error.
            path = self.points + side*(WIDTH/2+WALL_THICKNESS/2)*normals
            for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
                d = b-a
                self.walls.append(Box(f"wall_{side+1}_{i}", (a+b)/2,
                    (np.linalg.norm(d)/2+0.006, WALL_THICKNESS/2),
                    np.arctan2(d[1], d[0]), WALL_HEIGHT))
        self.obstacles = []
        self._obstacle_stations = []
        # Stratified stations guarantee clearance and the requested number.
        # Adjacent slot centers are >=1.3 m apart; jitter <=0.18 m per slot.
        if obstacles:
            slots = np.linspace(3.1, self.length - 3.1, obstacles + 2)[1:-1]
            for nominal in slots:
                station = nominal + rng.uniform(-0.18, 0.18)
                p, a = self.at(station)
                for attempt in range(100):
                    lateral = rng.uniform(0.13, 0.43)
                    hx = rng.uniform(0.09, 0.23)
                    offset = rng.uniform(-0.5 + lateral + 0.035, 0.5 - lateral - 0.035)
                    xy = p + offset * np.array([-np.sin(a), np.cos(a)])
                    corners = np.array([[i*hx, j*lateral] for i in (-1, 1) for j in (-1, 1)])
                    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                    if np.any(self.project(xy + corners @ rot.T)[1] > 0.47):
                        continue
                    break
                else:
                    # Compact centered fallback still respects the width.
                    xy, hx, lateral = p, 0.10, 0.13
                self.obstacles.append(Box(
                    f"obstacle_{len(self.obstacles):02d}", xy, (hx, lateral),
                    a, rng.uniform(0.05, 0.20)
                ))
                self._obstacle_stations.append(station)
        self.boxes = self.walls+self.obstacles

    def at(self, station):
        return np.array([np.interp(station,self.stations,self.points[:, i]) for i in (0,1)]), np.interp(station,self.stations,self.angles)

    def project(self, xy):
        xy = np.asarray(xy)
        a = self.points[:-1]
        d = self.points[1:]-a
        t = np.clip(np.sum((xy[...,None,:]-a)*d,axis=-1)/np.sum(d*d,axis=-1),0,1)
        err = xy[...,None,:]-a-t[...,None]*d
        dist = np.sum(err*err,axis=-1)
        idx = np.argmin(dist,axis=-1)
        take = lambda x: np.take_along_axis(x,idx[...,None],axis=-1)[...,0]
        return self.stations[idx]+take(t)*(self.stations[idx+1]-self.stations[idx]), np.sqrt(take(dist))

    @property
    def bounds(self):
        return self.points.min(0), self.points.max(0)

    def raster(self):
        lo, hi = self.bounds
        low = np.floor((lo-1.5)/RESOLUTION)*RESOLUTION
        high = hi+1.5
        nx, ny = np.ceil((high-low)/RESOLUTION).astype(int)+1
        result = np.zeros((ny, nx), dtype=np.float32)
        # Rasterize only each box's local axis-aligned bounding rectangle.
        for box in self.boxes:
            c, s = abs(np.cos(box.yaw)), abs(np.sin(box.yaw))
            half = np.array([c*box.half[0] + s*box.half[1],
                             s*box.half[0] + c*box.half[1]])
            lo = np.maximum(0, np.floor((box.xy - half - low) / RESOLUTION).astype(int))
            hi = np.minimum([nx - 1, ny - 1], np.ceil((box.xy + half - low) / RESOLUTION).astype(int))
            x, y = np.meshgrid(
                low[0] + np.arange(lo[0], hi[0]+1) * RESOLUTION,
                low[1] + np.arange(lo[1], hi[1]+1) * RESOLUTION
            )
            view = result[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
            mask = box.contains(np.stack((x, y), -1))
            view[mask] = np.maximum(view[mask], box.height)
        return low, result


class OpenTerrain:
    """Flat open arena with seeded low obstacles and an independent goal."""
    is_open = True
    progress_start = 0.0
    goal_radius = 0.5

    def __init__(self, seed=42, obstacles=DEFAULT_OBSTACLES, arena_size=DEFAULT_ARENA_SIZE,
                 goal_min_distance=DEFAULT_GOAL_MIN_DISTANCE, goal_max_distance=DEFAULT_GOAL_MAX_DISTANCE,
                 spawn_yaw_deg=180.0):
        if not (0 <= obstacles and 2.5 <= goal_min_distance <= goal_max_distance
                and arena_size / 2 >= goal_max_distance + 0.75):
            raise ValueError("Require nonnegative obstacles, 2.5 <= goal_min <= goal_max and arena half-size >= goal_max + 0.75 m")
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.bounds = (np.full(2, -arena_size / 2), np.full(2, arena_size / 2))
        self.spawn = np.zeros(2)
        bearing = rng.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(bearing), np.sin(bearing)])
        # Independent heading: a target may be ahead, sideways or directly behind.
        # Keep the original RNG draw so obstacle and goal locations never change.
        independent = float(rng.uniform(-np.pi, np.pi))
        self.spawn_heading = limit_spawn_heading(bearing, independent, spawn_yaw_deg)
        self.length = float(rng.uniform(goal_min_distance, goal_max_distance))
        self.goal = self.spawn + direction * self.length
        self.goal_station = self.length
        # Independent reproducible heading without changing obstacle RNG.
        self.goal_heading = float(np.random.default_rng([seed, 0x414D4532]).uniform(-np.pi, np.pi))
        self.points = np.stack((self.spawn, self.goal))
        self.stations = np.array([0.0, self.length])
        self.angles = np.array([bearing, bearing])
        self.headings = np.array([bearing])
        self.walls = []
        self.obstacles = []
        for i in range(obstacles):
            for attempt in range(3000):
                half = rng.uniform([0.10, 0.12], [0.32, 0.40])
                if i == 0:
                    # One obstacle crosses the direct route; both sides remain open.
                    half = rng.uniform([0.10, 0.12], [0.20, 0.26])
                    xy = self.spawn + self.length * 0.5 * direction
                else:
                    xy = rng.uniform(self.bounds[0] + 0.6, self.bounds[1] - 0.6)
                radius = np.linalg.norm(half)
                if min(np.linalg.norm(xy - self.spawn), np.linalg.norm(xy - self.goal)) < 0.95 + radius:
                    continue
                if any(np.linalg.norm(xy - b.xy) < radius + np.linalg.norm(b.half) + 0.12 for b in self.obstacles):
                    continue
                self.obstacles.append(Box(f"obstacle_{i:02d}", xy, tuple(half),
                                          rng.uniform(-np.pi, np.pi), rng.uniform(0.05, 0.20)))
                break
            else:
                raise ValueError("Cannot place requested obstacles; reduce count or enlarge arena")
        self.boxes = self.obstacles

    def project(self, xy):
        distance = np.linalg.norm(np.asarray(xy) - self.goal, axis=-1)
        return self.length - distance, distance

    raster = Corridor.raster


def make_terrain(mode, seed, obstacles=DEFAULT_OBSTACLES, arena_size=DEFAULT_ARENA_SIZE,
                 goal_min_distance=DEFAULT_GOAL_MIN_DISTANCE, goal_max_distance=DEFAULT_GOAL_MAX_DISTANCE,
                 spawn_yaw_deg=180.0):
    if mode == "open":
        return OpenTerrain(seed, obstacles, arena_size, goal_min_distance, goal_max_distance, spawn_yaw_deg)
    if mode in ("corridor", "obstacles"):
        return Corridor(seed, 0 if mode == "corridor" else obstacles)
    raise ValueError(f"Unknown terrain mode: {mode}")


def add_terrain_arguments(parser, default_mode="open", inherit=False):
    parser.add_argument("--terrain_mode", choices=("open", "obstacles", "corridor"), default=default_mode)
    parser.add_argument("--arena_size", type=float, default=None if inherit else DEFAULT_ARENA_SIZE)
    parser.add_argument("--goal_min_distance", type=float, default=None if inherit else DEFAULT_GOAL_MIN_DISTANCE)
    parser.add_argument("--goal_max_distance", type=float, default=None if inherit else DEFAULT_GOAL_MAX_DISTANCE)


def limit_spawn_heading(bearing, independent, max_degrees):
    if not np.isfinite(max_degrees) or not 0 <= max_degrees <= 180:
        raise ValueError("spawn_yaw_deg must be in [0, 180]")
    if max_degrees == 180:
        return float(independent)
    offset = (independent - bearing + np.pi) % (2 * np.pi) - np.pi
    return float((bearing + offset * max_degrees / 180 + np.pi) % (2 * np.pi) - np.pi)


def curriculum_yaw(iteration, start_deg, end_deg, duration):
    fraction = min(1.0, max(0.0, iteration / max(1, duration))) if duration else 1.0
    return start_deg + (end_deg - start_deg) * fraction


def terrain_from_args(args, seed, spawn_yaw_deg=None):
    return make_terrain(args.terrain_mode, seed, args.obstacles, args.arena_size,
                        args.goal_min_distance, args.goal_max_distance,
                        getattr(args, "spawn_yaw_deg", 180.0) if spawn_yaw_deg is None else spawn_yaw_deg)
