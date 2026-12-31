"""Terrain-grounded world model, contact supervision and differentiable imagination."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .model import BODIES, JOINTS, SOURCE
from .sim import GEOMS, NAMES, DT
from .control import (
    TRACK_SPEED_LIMIT, TRACK_RADIUS, JOINT_TORQUE_LIMIT, Q_TARGET_LIMIT,
    POSITION_KP, VELOCITY_KP, JOINT_SPEED_LIMIT, TRACK_KP, TRACK_TORQUE_LIMIT, filter_action,
)
from .reward_config import (RewardConfig, advance_contact, goal_scores, impact_cost,
                            joint_limit_cost, pitch_terrain_weight, pitch_regularization,
                            steering_weight, steering_regularization, track_roll_cost)
from .floor_contact import GROUND_GROUPS, SHELL_GROUPS
from typing import NamedTuple
from .scan_config import OBS, scan_grid
import xml.etree.ElementTree as ET

STATE = 38
ACTION = 6
CONTACT = len(NAMES)
DYN = 26  # position, local rotation, velocity/joints/belts, PI integral
LEARNING_VERSION = "normalized_multistep_ema_v1"


def mv(r,v):
    return (r@v.unsqueeze(-1)).squeeze(-1)


def exp(v):
    x,y,z = v.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*v.shape[:-1],3,3)
    t = (v.square().sum(-1)+1e-12).sqrt()[...,None,None]
    return torch.eye(3,device=v.device)+torch.sinc(t/torch.pi)*K+0.5*torch.sinc(t/(2*torch.pi)).square()*(K@K)


def log(r):
    v = torch.stack((r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]),-1)*0.5
    return v  # small 20 ms training increments


def quat_matrix(q):
    w,x,y,z = np.array(q)/np.linalg.norm(q)
    return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]


class Terrain(nn.Module):
    def __init__(self,corridor):
        super().__init__()
        low, h = corridor.raster()
        self.register_buffer("height",torch.tensor(h)[None,None])
        self.register_buffer("low",torch.tensor(low,dtype=torch.float32))
        self.register_buffer("extent",torch.tensor([(h.shape[1]-1)*0.04,(h.shape[0]-1)*0.04]))
        self.register_buffer("points",torch.tensor(corridor.points,dtype=torch.float32))
        self.register_buffer("stations",torch.tensor(corridor.stations,dtype=torch.float32))
        self.register_buffer("goal",torch.tensor(corridor.goal,dtype=torch.float32))
        self.register_buffer("goal_direction", torch.tensor(
            [np.cos(corridor.goal_heading), np.sin(corridor.goal_heading)], dtype=torch.float32))

        self.goal_station = corridor.goal_station
        self.progress_start = corridor.progress_start
        self.is_open = corridor.is_open
        self.register_buffer("arena_bounds", torch.tensor(np.array(corridor.bounds), dtype=torch.float32))
        # Merge only consecutive straight centerline chords. Arc vertices stay
        # intact, so nearest-segment geometry and arc-length interpolation agree.
        keep = np.ones(len(corridor.points), dtype=bool)
        change = np.abs(np.diff(corridor.angles)) > 1e-10
        keep[1:-1] = change[:-1] | change[1:]
        path = corridor.points[keep]
        stations = corridor.stations[keep]
        delta = np.diff(path, axis=0)
        self.register_buffer("project_start", torch.tensor(path[:-1], dtype=torch.float32))
        self.register_buffer("project_delta", torch.tensor(delta, dtype=torch.float32))
        self.register_buffer("project_inv_len2", torch.tensor(1 / (delta * delta).sum(-1), dtype=torch.float32))
        self.register_buffer("project_station", torch.tensor(stations[:-1], dtype=torch.float32))
        self.register_buffer("project_ds", torch.tensor(np.diff(stations), dtype=torch.float32))

    def query(self,xy):
        b = xy.shape[0]
        uv = 2*(xy-self.low)/self.extent-1
        h = F.grid_sample(self.height.expand(b,-1,-1,-1),uv.reshape(b,1,-1,2),
                          mode="bilinear",padding_mode="border",align_corners=True)
        return h.reshape(xy.shape[:-1])

    def project(self,xy):
        if self.is_open:
            distance = torch.sqrt((xy - self.goal).square().sum(-1) + 1e-8)
            return self.goal_station - distance, distance
        d = self.project_delta
        v = xy[..., None, :] - self.project_start
        t = ((v * d).sum(-1) * self.project_inv_len2).clamp(0, 1)
        distance = (v - t[..., None] * d).square().sum(-1)
        minimum, idx = distance.min(-1)
        val = torch.gather(t, -1, idx[..., None]).squeeze(-1)
        station = self.project_station[idx] + val * self.project_ds[idx]
        return station, minimum.clamp_min(1e-8).sqrt()

    def lookahead(self, xy, station=None):
        if self.is_open:
            return self.goal.expand_as(xy)
        if station is None:
            station, _ = self.project(xy)
        target = (station+1.5).clamp(max=self.goal_station)
        idx = torch.searchsorted(self.stations,target.contiguous()).clamp(1,len(self.stations)-1)
        t = (target-self.stations[idx-1])/(self.stations[idx]-self.stations[idx-1])
        return torch.lerp(self.points[idx-1],self.points[idx],t[:,None])


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        xml = ET.parse(SOURCE).getroot()
        bodies = {b.get("name"):b for b in xml.findall(".//body")}
        def attr(x,k,default):
            return [float(y) for y in x.get(k,default).split()]
        def reg(k,v):
            self.register_buffer(k,torch.tensor(np.array(v),dtype=torch.float32))
        self.parents = (0,1,0,3)
        self.geom_bodies = [BODIES.index(b) for b,g in GEOMS]
        reg("body_pos",[attr(bodies[b],"pos","0 0 0") for b in BODIES[1:]])
        reg("body_rot",[quat_matrix(attr(bodies[b],"quat","1 0 0 0")) for b in BODIES[1:]])
        # The base inertial origin is the actual base-link COM in the MJCF.
        reg("base_com", attr(bodies["base_link"].find("inertial"), "pos", "0 0 0"))
        joints = [bodies[b].find("joint") for b in BODIES[1:]]
        self.register_buffer("pitch_joint_indices", torch.tensor(
            [JOINTS.index("front_joint1"), JOINTS.index("back_joint1")], dtype=torch.long
        ))
        self.register_buffer("steering_joint_indices", torch.tensor(
            [JOINTS.index("front_joint2"), JOINTS.index("back_joint2")], dtype=torch.long
        ))
        # Horizontal footprint/look-ahead probes for both tracks, including
        # a little beyond each end so climbing can begin before contact.
        reg("posture_probe", [[x, y] for x in np.linspace(-1.2, 1.2, 17) for y in (-0.20, -0.10, 0.0, 0.10, 0.20)])
        reg("joint_pos",[attr(j,"pos","0 0 0") for j in joints])
        reg("joint_axis",[attr(j,"axis","0 0 1") for j in joints])
        points = []
        pad_axes = []
        pad_indices = []
        pad_belts = []
        shell_indices = []
        for i, (b, g) in enumerate(GEOMS):
            if g.get("class") == "track_pad":
                pad_indices.append(i)
                pad_belts.append(0 if b == "front_track" else 1)
                pad_axes.append(np.array(quat_matrix(attr(g, "quat", "1 0 0 0")))[:, 0])
            if g.get("name") in SHELL_GROUPS:
                shell_indices.append(i)
            pos = np.asarray(attr(g,"pos","0 0 0"))
            if g.get("fromto"):
                pos = np.asarray(attr(g,"fromto","")).reshape(2,3).mean(0)
                points.append(pos)
            else:
                r = np.array(quat_matrix(attr(g,"quat","1 0 0 0")))
                size = attr(g,"size","0 0 0")
                points.append(pos+r@np.array([0,0,-size[-1]]))
        reg("geom_points",points)
        reg("pad_axes", pad_axes)
        self.register_buffer("pad_indices", torch.tensor(pad_indices, dtype=torch.long))
        self.register_buffer("pad_belts", torch.tensor(pad_belts, dtype=torch.long))
        if len(shell_indices) != len(SHELL_GROUPS):
            raise RuntimeError("Expected all five collision shells in the geometry table")
        self.register_buffer("shell_indices", torch.tensor(shell_indices, dtype=torch.long))
        self.register_buffer("track_bodies", torch.tensor(
            [BODIES.index("front_track"), BODIES.index("back_track")], dtype=torch.long
        ))
        reg("scan", scan_grid())

    def kinematics(self, s, return_body_positions=False):
        p,r = s[:,:3],s[:,3:12].reshape(-1,3,3)
        ps,rs = [p],[r]
        for i,parent in enumerate(self.parents):
            base = rs[parent]@self.body_rot[i]
            jp = ps[parent]+mv(rs[parent],self.body_pos[i])+mv(base,self.joint_pos[i])
            rr = base@exp(s[:,18+i:19+i]*self.joint_axis[i])
            ps.append(jp-mv(rr,self.joint_pos[i]))
            rs.append(rr)
        body_p = torch.stack(ps, 1)
        body_r = torch.stack(rs, 1)
        geom_r = body_r[:, self.geom_bodies]
        points = body_p[:, self.geom_bodies] + mv(geom_r, self.geom_points)
        if return_body_positions:
            return points, body_r, geom_r, body_p
        return points, body_r, geom_r

    def track_roll_rates(self, q, dq, base_local_w):
        # Propagate angular velocity through the four hinge joints. Each
        # vector is expressed in its own body frame, not the base frame.
        angular = [base_local_w]
        for i, parent in enumerate(self.parents):
            axis = self.joint_axis[i]
            relative_rotation = self.body_rot[i] @ exp(q[:, i:i+1] * axis)
            angular.append(mv(relative_rotation.transpose(-1, -2), angular[parent])
                           + dq[:, i:i+1] * axis)
        return torch.stack((angular[2][:, 0], angular[4][:, 0]), -1)

    def positions(self, s):
        return self.kinematics(s)[0]


def terrain_scan(s, terrain, geometry, relative=False):
    """Two independently yaw-aligned grids; each follows its articulated track."""
    _, body_r, _, body_p = geometry.kinematics(s, return_body_positions=True)
    centers = body_p[:, geometry.track_bodies]
    rotations = body_r[:, geometry.track_bodies]
    axis = rotations[..., :2, 0]
    # Near vertical, recover yaw from the track's lateral axis.
    lateral_axis = rotations[..., :2, 1]
    fallback = torch.stack((lateral_axis[..., 1], -lateral_axis[..., 0]), -1)
    axis = F.normalize(torch.where(axis.norm(dim=-1, keepdim=True) > 0.05, axis, fallback), dim=-1)
    lateral = torch.stack((-axis[..., 1], axis[..., 0]), -1)
    xy = (centers[:, :, None, :2]
          + geometry.scan[None, None, :, 0:1] * axis[:, :, None, :]
          + geometry.scan[None, None, :, 1:2] * lateral[:, :, None, :])
    height = terrain.query(xy)
    if relative:
        height = height - centers[:, :, None, 2]
    r = s[:, 3:12].reshape(-1, 3, 3)
    front = F.normalize(-r[:, :2, 0], dim=-1)
    side = torch.stack((-front[:, 1], front[:, 0]), -1)
    return xy.flatten(1, 2), height.flatten(1, 2), front, side


def observe(s, terrain, geometry, remaining=None, contact_fraction=None):
    r = s[:, 3:12].reshape(-1, 3, 3)
    rt = r.transpose(-1, -2)
    local = torch.cat((r[:, 2, :], mv(rt, s[:, 12:15]), mv(rt, s[:, 15:18]), s[:, 18:]), -1)
    _, height, front, side = terrain_scan(s, terrain, geometry, relative=True)
    delta = terrain.goal - s[:, :2]
    distance = torch.sqrt(delta.square().sum(-1) + 1e-8)
    unit = delta / distance[:, None]
    clipped = unit * distance.clamp_max(5.0)[:, None]
    if remaining is None:
        remaining = torch.ones_like(distance)
    if contact_fraction is None:
        contact_fraction = torch.zeros_like(distance)
    desired = terrain.goal_direction
    goal_features = torch.stack(((clipped * front).sum(-1), (clipped * side).sum(-1),
                                 (unit * side).sum(-1), (unit * front).sum(-1),
                                 remaining.clamp(0, 1), (desired * side).sum(-1),
                                 (desired * front).sum(-1), contact_fraction.clamp(0, 1)), -1)
    return torch.cat((local, height, goal_features), -1)


def mlp(inp,out,width=256):
    return nn.Sequential(nn.Linear(inp,width),nn.LayerNorm(width),nn.SiLU(),
                         nn.Linear(width,width),nn.SiLU(),nn.Linear(width,out))


class RunningNorm(nn.Module):
    """Numerically stable running moments saved as regular checkpoint buffers."""

    def __init__(self, dim, eps=0.01):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = eps

    @torch.no_grad()
    def update(self, values):
        values = values.reshape(-1, values.shape[-1]).float()
        if not len(values):
            return
        mean = values.mean(0)
        var = values.var(0, unbiased=False)
        count = self.count + len(values)
        delta = mean - self.mean
        self.var.copy_((self.var * self.count + var * len(values)
                        + delta.square() * self.count * len(values) / count) / count)
        self.mean.add_(delta * (len(values) / count))
        self.count.copy_(count)

    def std(self):
        return (self.var + self.eps ** 2).sqrt()

    def forward(self, values):
        return ((values - self.mean) / self.std()).clamp(-10, 10)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RunningNorm(OBS)
        self.net = mlp(OBS, 6)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, x):
        return self.net(self.norm(x)).tanh()


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RunningNorm(OBS)
        self.net = mlp(OBS, 1)

    def forward(self, x):
        return self.net(self.norm(x))


@torch.no_grad()
def update_ema(ema, actor, decay):
    for target, source in zip(ema.parameters(), actor.parameters()):
        target.lerp_(source, 1.0 - decay)
    # Statistics are exact copies, never exponentially averaged twice.
    for target, source in zip(ema.buffers(), actor.buffers()):
        target.copy_(source)


def require_learning_version(checkpoint):
    if checkpoint.get("learning_version") != LEARNING_VERSION:
        raise ValueError("Checkpoint uses an older learning architecture; start a new training run.")


def state_delta(s, nxt):
    r = s[:, 3:12].reshape(-1, 3, 3)
    rn = nxt[:, 3:12].reshape(-1, 3, 3)
    return torch.cat((nxt[:, :3] - s[:, :3], log(r.transpose(-1, -2) @ rn),
                      nxt[:, 12:28] - s[:, 12:28], nxt[:, 34:38] - s[:, 34:38]), -1)


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        inp = OBS + ACTION + CONTACT * 3
        self.in_norm = RunningNorm(inp)
        self.delta_norm = RunningNorm(DYN, eps=0.01)
        self.trunk = mlp(inp, 256)
        self.contact = nn.Linear(256, CONTACT * 3)
        self.ground_contact = nn.Linear(256, GROUND_GROUPS)
        nn.init.zeros_(self.ground_contact.weight)
        nn.init.zeros_(self.ground_contact.bias)
        self.dynamics = mlp(256 + CONTACT * 3, DYN)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

    def inputs(self, s, a, terrain, geometry, observation=None, remaining=None, contact_fraction=None):
        xyz = geometry.positions(s)
        h = terrain.query(xyz[..., :2])
        local = xyz - s[:, None, :3]
        geo = torch.stack((local[..., 0], local[..., 1], xyz[..., 2] - h), -1)
        if observation is None:
            observation = observe(s, terrain, geometry, remaining, contact_fraction)
        return torch.cat((observation, a, geo.flatten(1)), -1)

    def forward(self, s, a, terrain, geometry, observation=None, remaining=None, contact_fraction=None):
        features = self.inputs(s, a, terrain, geometry, observation, remaining, contact_fraction)
        x = self.trunk(self.in_norm(features))
        force = self.contact(x).reshape(-1, CONTACT, 3) * 50
        d = self.dynamics(torch.cat((x, force.flatten(1) / 50), -1))
        d = d * self.delta_norm.std() + self.delta_norm.mean
        r = s[:, 3:12].reshape(-1, 3, 3)
        next_r = r @ exp(d[:, 3:6])
        filtered = filter_action(torch, s[:, 28:34], a)
        nxt = torch.cat((s[:, :3] + d[:, :3], next_r.flatten(1),
                         s[:, 12:26] + d[:, 6:20],
                         (s[:, 26:28] + d[:, 20:22]).clamp(-TRACK_SPEED_LIMIT, TRACK_SPEED_LIMIT),
                         filtered, (s[:, 34:38] + d[:, 22:26]).clamp(-1.0, 1.0)), -1)
        ground_force = self.ground_contact(x) * 50
        return nxt, force, ground_force


def posture_context(s, terrain, geometry):
    # Both regularizers share the same base-aligned terrain sample. Gates
    # depend on the pre-action state, and cannot be optimized through directly.
    with torch.no_grad():
        r = s[:, 3:12].reshape(-1, 3, 3)
        front = F.normalize(-r[:, :2, 0], dim=-1)
        lateral = torch.stack((-front[:, 1], front[:, 0]), -1)
        probe = geometry.posture_probe
        xy = s[:, None, :2] + probe[None, :, :1] * front[:, None] + probe[None, :, 1:] * lateral[:, None]
        height = terrain.query(xy)
        variation = height.amax(-1) - height.amin(-1)
    return front, variation


def pitch_posture_cost(s, nxt, terrain, geometry, config, context=None, target=None):
    _, variation = posture_context(s, terrain, geometry) if context is None else context
    weight = pitch_terrain_weight(torch, variation, config)
    pitch = nxt[:, 18:22].index_select(1, geometry.pitch_joint_indices)
    velocity = nxt[:, 22:26].index_select(1, geometry.pitch_joint_indices)
    target = None if target is None else target.index_select(1, geometry.pitch_joint_indices)
    return pitch_regularization(pitch, velocity, weight, config, target)


def steering_posture_cost(s, nxt, terrain, geometry, config, context=None, target=None):
    front, variation = posture_context(s, terrain, geometry) if context is None else context
    with torch.no_grad():
        xy = s[:, :2]
        goal_delta = terrain.goal - xy
        distance = goal_delta.norm(dim=-1)
        target_delta = terrain.lookahead(xy) - xy
        target = F.normalize(target_delta, dim=-1, eps=1e-6)
        target_error = (front * target).sum(-1).clamp(-1.0, 1.0).acos()
        heading_error = (front * terrain.goal_direction).sum(-1).clamp(-1.0, 1.0).acos()
        # Near the goal, allow steering for the required final heading.
        near = torch.sigmoid((config.goal_radius - distance) / 0.06)
        weight = torch.lerp(steering_weight(torch, target_error, variation, config),
                            steering_weight(torch, heading_error, variation, config), near)
    steering = nxt[:, 18:22].index_select(1, geometry.steering_joint_indices)
    target = None if target is None else target.index_select(1, geometry.steering_joint_indices)
    return steering_regularization(steering, weight, config, target)


class RewardResult(NamedTuple):
    value: torch.Tensor
    done: torch.Tensor
    success: torch.Tensor
    progress: torch.Tensor
    base_fall: torch.Tensor
    track_fall: torch.Tensor
    outside: torch.Tensor
    unsafe: torch.Tensor
    contact_timeout: torch.Tensor
    contact_age: torch.Tensor
    pos_score: torch.Tensor
    heading_score: torch.Tensor
    move_score: torch.Tensor
    stand_score: torch.Tensor
    face_score: torch.Tensor
    lateral_cost: torch.Tensor
    roll_cost: torch.Tensor
    action_rate: torch.Tensor
    power: torch.Tensor
    joint_velocity_cost: torch.Tensor
    impact: torch.Tensor
    joint_limit: torch.Tensor
    speed_mps: torch.Tensor
    inside_goal: torch.Tensor
    pitch_posture: torch.Tensor
    track_roll_cost: torch.Tensor
    steering_posture: torch.Tensor


def reward(s, nxt, a, terrain, geometry, force, config=RewardConfig(), *,
           ground_force, contact_age, remaining_seconds):
    """Reference AME2 reward, with delayed shell-floor contact termination."""
    p = nxt[:, :3]
    rotation = nxt[:, 3:12].reshape(-1, 3, 3)
    v, w = nxt[:, 12:15], nxt[:, 15:18]
    q, dq = nxt[:, 18:22], nxt[:, 22:26]
    omega, filtered = nxt[:, 26:28], nxt[:, 28:34]
    delta = terrain.goal - p[:, :2]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    direction = F.normalize(delta, dim=-1, eps=1e-6)
    forward = F.normalize(-rotation[:, :2, 0], dim=-1, eps=1e-6)
    face = (forward * direction).sum(-1)
    head = (forward * terrain.goal_direction).sum(-1)
    speed = torch.linalg.vector_norm(v[:, :2], dim=-1)
    moving_cos = (v[:, :2] * direction).sum(-1) / speed.clamp_min(1e-4)
    pos, heading, move, stand, face_score = goal_scores(
        torch, distance, face, head, speed, moving_cos, w.square().sum(-1),
        rotation[:, 2, 2], remaining_seconds, config
    )
    local_v = mv(rotation.transpose(-1, -2), v)
    local_w = mv(rotation.transpose(-1, -2), w)
    progress, lateral = terrain.project(p[:, :2])
    if terrain.is_open:
        outside = ((p[:, :2] < terrain.arena_bounds[0] + 1.0) |
                   (p[:, :2] > terrain.arena_bounds[1] - 1.0)).any(-1)
    else:
        outside = lateral > 0.7
    contact_age, base_fall, track_fall, contact_timeout = advance_contact(
        torch, ground_force, contact_age, config, DT
    )
    clear = p[:, 2] - terrain.query(p[:, :2])
    # No angle-based fall termination. Keep reference non-fall safety bounds.
    unsafe = outside | (p[:, 2] < -0.28) | (clear > 1.7) | contact_timeout
    deadline = remaining_seconds <= 1e-5
    inside_goal = distance < config.goal_radius
    success = deadline & inside_goal & ~unsafe

    # Use the existing Newton controller instead of the reference PD gains.
    action_rate = (filtered - s[:, 28:34]).square().sum(-1)
    desired_q = filtered[:, 1:5] * Q_TARGET_LIMIT
    desired_dq = (POSITION_KP * (desired_q - q)).clamp(-JOINT_SPEED_LIMIT, JOINT_SPEED_LIMIT)
    torque = (VELOCITY_KP * (desired_dq - dq)
              + nxt[:, 34:38] * JOINT_TORQUE_LIMIT).clamp(-JOINT_TORQUE_LIMIT, JOINT_TORQUE_LIMIT)
    belt_target = filtered[:, [0, 5]] * TRACK_SPEED_LIMIT
    belt_torque = (TRACK_KP * (belt_target - omega)).clamp(-TRACK_TORQUE_LIMIT, TRACK_TORQUE_LIMIT)
    belt_torque = torch.where(belt_target != 0.0, belt_torque, 0.0)
    power = (torque * dq).abs().sum(-1) + (belt_torque * omega).abs().sum(-1)
    shell_magnitude = torch.linalg.vector_norm(force[:, geometry.shell_indices], dim=-1)
    impact = impact_cost(torch, shell_magnitude, config)
    joint_limit = joint_limit_cost(torch, q, config)
    lateral_cost = local_v[:, 1].square()
    roll_cost = local_w[:, 0].square()
    joint_velocity_cost = dq.square().sum(-1)
    posture = posture_context(s, terrain, geometry)
    # Penalize the requested normalized angle directly, even before the
    # filtered controller or learned dynamics can move the physical joint.
    joint_target = a[:, 1:5].clamp(-1.0, 1.0)
    pitch_cost = pitch_posture_cost(s, nxt, terrain, geometry, config, posture, joint_target)
    steering_cost = steering_posture_cost(s, nxt, terrain, geometry, config, posture, joint_target)
    track_roll = track_roll_cost(geometry.track_roll_rates(q, dq, local_w))
    value = DT * (
        config.goal_position * pos + config.goal_heading * heading
        + config.move * move + config.stand * stand + config.face * face_score
        - config.lateral_velocity * lateral_cost - config.roll_velocity * roll_cost
        - config.action_rate * action_rate - config.power * power
        - config.joint_velocity * joint_velocity_cost - config.impact * impact
        - config.joint_limit * joint_limit - config.pitch_posture * pitch_cost
        - config.track_roll_velocity * track_roll - config.steering_posture * steering_cost
        - config.unsafe * unsafe.float()
    )
    return RewardResult(value, unsafe | deadline, success, progress, base_fall, track_fall,
                        outside, unsafe, contact_timeout, contact_age, pos, heading, move,
                        stand, face_score, lateral_cost, roll_cost, action_rate, power,
                        joint_velocity_cost, impact, joint_limit, speed, inside_goal, pitch_cost, track_roll, steering_cost)
