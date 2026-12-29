"""One-metre clear-width corridor, rounded bends and seeded box obstacles."""
from dataclasses import dataclass
import numpy as np

WIDTH = 1.0
WALL_HEIGHT = 1.0
WALL_THICKNESS = 0.10
RESOLUTION = 0.04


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
    def __init__(self, seed=42, obstacles=12, radius=1.5):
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

    def raster(self):
        low = np.floor((self.points.min(0)-1.5)/RESOLUTION)*RESOLUTION
        high = self.points.max(0)+1.5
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
