"""Terrain-grounded world model, contact supervision and differentiable imagination."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .model import BODIES, JOINTS, SOURCE
from .sim import GEOMS, NAMES, DT
from .control import (
    TRACK_SPEED_LIMIT, TRACK_RADIUS, JOINT_TORQUE_LIMIT, Q_TARGET_LIMIT,
    POSITION_KP, VELOCITY_KP, JOINT_SPEED_LIMIT, filter_action,
)
from .reward_config import (RewardConfig, ground_contact_cost, posture_costs,
                            motion_rewards, advance_settle)
from .floor_contact import GROUND_GROUPS
from typing import NamedTuple
from .scan_config import OBS, scan_grid
import xml.etree.ElementTree as ET

STATE = 38
ACTION = 6
CONTACT = len(NAMES)
DYN = 32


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
        # Horizontal footprint/look-ahead probes for both tracks, including
        # a little beyond each end so climbing can begin before contact.
        reg("posture_probe", [[x, y] for x in (-0.45, 0.0, 0.45) for y in (-0.12, 0.0, 0.12)])
        reg("joint_pos",[attr(j,"pos","0 0 0") for j in joints])
        reg("joint_axis",[attr(j,"axis","0 0 1") for j in joints])
        points = []
        pad_axes = []
        pad_indices = []
        pad_belts = []
        nontrack = []
        for i, (b, g) in enumerate(GEOMS):
            if g.get("class") == "track_pad":
                pad_indices.append(i)
                pad_belts.append(0 if b == "front_track" else 1)
                pad_axes.append(np.array(quat_matrix(attr(g, "quat", "1 0 0 0")))[:, 0])
            elif g.get("name") != "base_link_pad":
                nontrack.append(i)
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
        self.register_buffer("nontrack_indices", torch.tensor(nontrack, dtype=torch.long))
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


def observe(s, terrain, geometry, remaining=None):
    r = s[:, 3:12].reshape(-1, 3, 3)
    rt = r.transpose(-1, -2)
    local = torch.cat((r[:, 2, :], mv(rt, s[:, 12:15]), mv(rt, s[:, 15:18]), s[:, 18:]), -1)
    _, height, front, side = terrain_scan(s, terrain, geometry, relative=True)
    delta = terrain.lookahead(s[:, :2]) - s[:, :2]
    distance = torch.sqrt(delta.square().sum(-1) + 1e-8)
    unit = delta / distance[:, None]
    clipped = unit * distance.clamp_max(5.0)[:, None]
    if remaining is None:
        remaining = torch.ones_like(distance)
    goal_features = torch.stack(((clipped * front).sum(-1), (clipped * side).sum(-1),
                                 (unit * side).sum(-1), (unit * front).sum(-1),
                                 remaining.clamp(0, 1)), -1)
    return torch.cat((local, height, goal_features), -1)


def mlp(inp,out,width=256):
    return nn.Sequential(nn.Linear(inp,width),nn.LayerNorm(width),nn.SiLU(),
                         nn.Linear(width,width),nn.SiLU(),nn.Linear(width,out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS,6)
    def forward(self,x):
        return self.net(x).tanh()


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = mlp(OBS+ACTION+CONTACT*3,256)
        self.contact = nn.Linear(256,CONTACT*3)
        self.ground_contact = nn.Linear(256, GROUND_GROUPS)
        nn.init.zeros_(self.ground_contact.weight)
        nn.init.zeros_(self.ground_contact.bias)
        self.dynamics = mlp(256+CONTACT*3, STATE-6)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)
    def forward(self,s,a,terrain,geometry, observation=None, remaining=None):
        xyz = geometry.positions(s)
        h = terrain.query(xyz[...,:2])
        # Contact geometry uses terrain heights plus relative pad position.
        local = xyz-s[:,None,:3]
        geo = torch.stack((local[...,0],local[...,1],xyz[...,2]-h),-1)
        if observation is None:
            observation = observe(s, terrain, geometry, remaining)
        x = self.trunk(torch.cat((observation, a, geo.flatten(1)), -1))
        force = self.contact(x).reshape(-1,CONTACT,3)*50
        d = self.dynamics(torch.cat((x,force.flatten(1)/50),-1))
        r = s[:,3:12].reshape(-1,3,3)
        # World position increment, small local rotation, all nonrotation state.
        next_r = r@exp(d[:,3:6]*0.1)
        nxt = torch.cat((s[:,:3]+d[:,:3]*0.1,next_r.flatten(1),s[:,12:]+d[:,6:]*0.1),-1)
        # Filtered actions are exactly known, not learned.
        filtered = filter_action(torch, s[:, 28:34], a)
        nxt = torch.cat((nxt[:,:26],nxt[:,26:28].clamp(-TRACK_SPEED_LIMIT,TRACK_SPEED_LIMIT),filtered,nxt[:,34:].clamp(-1.0,1.0)),1)
        ground_force = self.ground_contact(x) * 50
        return nxt, force, ground_force


class RewardResult(NamedTuple):
    value: torch.Tensor
    done: torch.Tensor
    success: torch.Tensor
    progress: torch.Tensor
    base_fall: torch.Tensor
    track_fall: torch.Tensor
    outside: torch.Tensor
    ground_contact_cost: torch.Tensor
    collision_cost: torch.Tensor
    effort_cost: torch.Tensor
    slip_cost: torch.Tensor
    pitch_change_cost: torch.Tensor
    pitch_neutral_cost: torch.Tensor
    base_height_cost: torch.Tensor
    base_height_m: torch.Tensor
    move_score: torch.Tensor
    settle_score: torch.Tensor
    speed_mps: torch.Tensor
    inside_goal: torch.Tensor
    settle_age: torch.Tensor


def reward(s, nxt, a, terrain, geometry, force, config=RewardConfig(), *, ground_force, settle_age):
    """Same differentiable reward for measured and predicted contact forces."""
    old_points = geometry.positions(s)
    points, body_r, geom_r, body_p = geometry.kinematics(nxt, return_body_positions=True)
    station, lateral = terrain.project(torch.stack((s[:, :2], nxt[:, :2]), 1))
    p0, p1 = station[:, 0], station[:, 1]
    dist = lateral[:, 1]
    delta = terrain.goal - nxt[:, :2]
    end = torch.sqrt(delta.square().sum(-1) + 1e-8)
    if terrain.is_open:
        radius = config.goal_radius
        inside_goal = end <= radius
        outside = ((nxt[:, :2] < terrain.arena_bounds[0]) |
                   (nxt[:, :2] > terrain.arena_bounds[1])).any(-1)
        facing = F.normalize(-nxt[:, 3:12].reshape(-1, 3, 3)[:, :2, 0], dim=-1)
        far = torch.sigmoid((end - config.goal_radius) / 0.05)
        goal_bonus = DT * (config.goal_proximity / (1 + 0.25 * end.square())
                           + config.goal_facing * far * (facing * delta / end[:, None]).sum(-1))
    else:
        radius = 0.35
        inside_goal = (p1 >= terrain.goal_station - 0.15) & (end < radius)
        outside = dist > 0.7
        goal_bonus = torch.zeros_like(end)
    ground_cost, base_fall, track_fall = ground_contact_cost(torch, ground_force, config)
    # Grounded shells are a cost, never a terminal condition.
    failure = outside
    inside_goal = inside_goal & ~failure
    direction = delta if terrain.is_open else terrain.lookahead(nxt[:, :2], p1) - nxt[:, :2]
    move_score, settle_score, stopped = motion_rewards(
        torch, nxt[:, 12:15], nxt[:, 15:18], nxt[:, 22:26],
        TRACK_RADIUS * nxt[:, 26:28], direction, end, radius, config
    )
    move_score = torch.where(failure | inside_goal, 0.0, move_score)
    settle_score = torch.where(inside_goal, settle_score, 0.0)
    settle_age, success = advance_settle(torch, inside_goal, stopped, settle_age, config, DT)
    motion_bonus = DT * (config.move_reward * move_score + config.settle_reward * settle_score)


    # The force label is per-geometry mean net force in world coordinates.
    # base_link_pad is an intentional support, not a shell collision.
    magnitude = torch.linalg.vector_norm(force, dim=-1)
    collision = ((magnitude[:, geometry.nontrack_indices] - config.contact_force_deadband)
                 .clamp_min(0).sum(-1) / config.contact_force_scale).clamp_max(3.0)

    # Reconstruct the saturated PI output from the end-of-step controller
    # state. This is an effort proxy, not integrated electrical energy.
    desired_q = nxt[:, 29:33] * Q_TARGET_LIMIT
    desired_dq = (POSITION_KP * (desired_q - nxt[:, 18:22])).clamp(
        -JOINT_SPEED_LIMIT, JOINT_SPEED_LIMIT
    )
    torque = (VELOCITY_KP * (desired_dq - nxt[:, 22:26])
              + nxt[:, 34:38] * JOINT_TORQUE_LIMIT).clamp(-JOINT_TORQUE_LIMIT, JOINT_TORQUE_LIMIT)
    effort = (torque / JOINT_TORQUE_LIMIT).square().mean(-1)

    # The moving surface runs along each pad's local +X. Ground-relative
    # tangential velocity is pad-point motion plus belt surface velocity.
    pad = geometry.pad_indices
    axis = mv(geom_r[:, pad], geometry.pad_axes)
    point_velocity = (points[:, pad] - old_points[:, pad]) / DT
    tangential = (point_velocity * axis).sum(-1)
    belt_velocity = TRACK_RADIUS * nxt[:, 26:28][:, geometry.pad_belts]
    contact_weight = (magnitude[:, pad].detach() / config.slip_contact_scale).clamp(0, 1)
    slip = (((tangential + belt_velocity) / (TRACK_RADIUS * TRACK_SPEED_LIMIT))
            .square().clamp_max(4.0) * contact_weight).sum(-1) / contact_weight.sum(-1).clamp_min(1.0)

    # Use small terrain probes around each articulated track and the base.
    # Derive height from the inertial COM, relative to the terrain under it.
    com = body_p[:, 0] + mv(body_r[:, 0], geometry.base_com)
    centers = body_p[:, geometry.track_bodies, :2]
    rotations = body_r[:, geometry.track_bodies]
    axis = rotations[..., :2, 0]
    lateral_axis = rotations[..., :2, 1]
    fallback = torch.stack((lateral_axis[..., 1], -lateral_axis[..., 0]), -1)
    axis = F.normalize(torch.where(axis.norm(dim=-1, keepdim=True) > 0.05, axis, fallback), dim=-1)
    side = torch.stack((-axis[..., 1], axis[..., 0]), -1)
    probe = geometry.posture_probe
    xy = (centers[:, :, None] + axis[:, :, None] * probe[None, None, :, 0:1]
          + side[:, :, None] * probe[None, None, :, 1:2])
    heights = terrain.query(torch.cat((com[:, None, :2], xy.flatten(1, 2)), dim=1))
    base_height = com[:, 2] - heights[:, 0]
    # Stop gradients through the terrain-dependent relief weight: avoid
    # rewarding movement toward an obstacle solely to reduce posture costs.
    roughness = (heights.amax(-1) - heights.amin(-1)).detach()
    pitch = geometry.pitch_joint_indices
    pitch_delta = (a - s[:, 28:34])[:, 1:5].index_select(1, pitch)
    pitch_angles = nxt[:, 18:22].index_select(1, pitch)
    pitch_change, pitch_neutral, height_cost = posture_costs(
        torch, pitch_delta, pitch_angles, base_height, roughness, config, Q_TARGET_LIMIT
    )

    value = (config.progress * (p1 - p0) - config.time + goal_bonus + motion_bonus
             - config.action * a.square().mean(-1)
             - config.smoothness * (a - s[:, 28:34]).square().mean(-1)
             - config.ground_contact * ground_cost - config.nontrack_contact * collision
             - config.joint_effort * effort - config.belt_slip * slip
             - config.pitch_change * pitch_change - config.pitch_neutral * pitch_neutral
             - config.base_height * height_cost
             + config.success * success.float() - config.failure * failure.float())
    return RewardResult(value, failure | success, success, p1, base_fall, track_fall, outside,
                        ground_cost, collision, effort, slip, pitch_change, pitch_neutral, height_cost, base_height,
                        move_score, settle_score, nxt[:, 12:14].norm(dim=-1), inside_goal, settle_age)
