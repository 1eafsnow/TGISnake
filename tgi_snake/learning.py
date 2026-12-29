"""Terrain-grounded world model, contact supervision and differentiable imagination."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .model import BODIES, JOINTS, SOURCE
from .sim import GEOMS, NAMES, DT
from .control import TRACK_SPEED_LIMIT, filter_action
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

    def query(self,xy):
        b = xy.shape[0]
        uv = 2*(xy-self.low)/self.extent-1
        h = F.grid_sample(self.height.expand(b,-1,-1,-1),uv.reshape(b,1,-1,2),
                          mode="bilinear",padding_mode="border",align_corners=True)
        return h.reshape(xy.shape[:-1])

    def project(self,xy):
        d = self.points[1:]-self.points[:-1]
        v = xy[...,None,:]-self.points[:-1]
        t = (v*d).sum(-1)/d.square().sum(-1)
        t = t.clamp(0,1)
        dist = (v-t[...,None]*d).square().sum(-1)
        idx = dist.argmin(-1)
        val = torch.gather(t,-1,idx[...,None]).squeeze(-1)
        station = self.stations[idx]+val*(self.stations[idx+1]-self.stations[idx])
        return station, torch.gather(dist,-1,idx[...,None]).squeeze(-1).clamp_min(1e-8).sqrt()

    def lookahead(self,xy):
        station,_ = self.project(xy)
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
        joints = [bodies[b].find("joint") for b in BODIES[1:]]
        reg("joint_pos",[attr(j,"pos","0 0 0") for j in joints])
        reg("joint_axis",[attr(j,"axis","0 0 1") for j in joints])
        points = []
        for b,g in GEOMS:
            pos = np.asarray(attr(g,"pos","0 0 0"))
            if g.get("fromto"):
                pos = np.asarray(attr(g,"fromto","")).reshape(2,3).mean(0)
                points.append(pos)
            else:
                r = np.array(quat_matrix(attr(g,"quat","1 0 0 0")))
                size = attr(g,"size","0 0 0")
                points.append(pos+r@np.array([0,0,-size[-1]]))
        reg("geom_points",points)
        reg("scan", scan_grid())

    def positions(self,s):
        p,r = s[:,:3],s[:,3:12].reshape(-1,3,3)
        ps,rs = [p],[r]
        for i,parent in enumerate(self.parents):
            base = rs[parent]@self.body_rot[i]
            jp = ps[parent]+mv(rs[parent],self.body_pos[i])+mv(base,self.joint_pos[i])
            rr = base@exp(s[:,18+i:19+i]*self.joint_axis[i])
            ps.append(jp-mv(rr,self.joint_pos[i]))
            rs.append(rr)
        p = torch.stack(ps,1)[:,self.geom_bodies]
        r = torch.stack(rs,1)[:,self.geom_bodies]
        return p+mv(r,self.geom_points)


def terrain_scan(s, terrain, geometry):
    """Shared actor terrain observation and debug viewer.

    XY follows base yaw, not pitch/roll. Heights are exactly the terrain
    values queried by the policy before subtracting the base height.
    """
    r = s[:, 3:12].reshape(-1, 3, 3)
    front = F.normalize(-r[:, :2, 0], dim=-1)
    side = torch.stack((-front[:, 1], front[:, 0]), -1)
    xy = (s[:, None, :2]
          - geometry.scan[None, :, 0:1] * front[:, None, :]
          + geometry.scan[None, :, 1:2] * side[:, None, :])
    return xy, terrain.query(xy), front, side


def observe(s,terrain,geometry):
    r = s[:,3:12].reshape(-1,3,3)
    rt = r.transpose(-1,-2)
    local = torch.cat((r[:,2,:],mv(rt,s[:,12:15]),mv(rt,s[:,15:18]),s[:,18:]),-1)
    # 29 proprio dimensions: 9 base + 20 joint/belt/controller state.
    _, sampled_height, front, side = terrain_scan(s, terrain, geometry)
    height = sampled_height - s[:, 2:3]
    delta = terrain.lookahead(s[:,:2])-s[:,:2]
    progress,dist = terrain.project(s[:,:2])
    goal_features = torch.stack(((delta*front).sum(-1),(delta*side).sum(-1),
                                  (terrain.goal_station-progress)/20,dist,s[:,2]),-1)
    return torch.cat((local,height,goal_features),-1)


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
        self.dynamics = mlp(256+CONTACT*3, STATE-6)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

    def forward(self,s,a,terrain,geometry):
        xyz = geometry.positions(s)
        h = terrain.query(xyz[...,:2])
        # Contact geometry uses terrain heights plus relative pad position.
        local = xyz-s[:,None,:3]
        geo = torch.stack((local[...,0],local[...,1],xyz[...,2]-h),-1)
        x = self.trunk(torch.cat((observe(s,terrain,geometry),a,geo.flatten(1)),-1))
        force = self.contact(x).reshape(-1,CONTACT,3)*50
        d = self.dynamics(torch.cat((x,force.flatten(1)/50),-1))
        r = s[:,3:12].reshape(-1,3,3)
        # World position increment, small local rotation, all nonrotation state.
        next_r = r@exp(d[:,3:6]*0.1)
        nxt = torch.cat((s[:,:3]+d[:,:3]*0.1,next_r.flatten(1),s[:,12:]+d[:,6:]*0.1),-1)
        # Filtered actions are exactly known, not learned.
        filtered = filter_action(torch, s[:, 28:34], a)
        nxt = torch.cat((nxt[:,:26],nxt[:,26:28].clamp(-TRACK_SPEED_LIMIT,TRACK_SPEED_LIMIT),filtered,nxt[:,34:].clamp(-1.0,1.0)),1)
        return nxt,force


def reward(s,nxt,a,terrain,geometry):
    p0,_ = terrain.project(s[:,:2])
    p1,dist = terrain.project(nxt[:,:2])
    end = torch.linalg.norm(nxt[:,:2]-terrain.goal,dim=-1)
    success = (p1>=terrain.goal_station-0.15)&(end<0.35)
    # Probe points include all track pads and shell collision bodies.
    pts = geometry.positions(nxt)
    _, lateral = terrain.project(pts[...,:2])
    wall = (lateral-0.46).clamp_min(0).mean(-1)
    fallen = (nxt[:,11]<0.25)|(nxt[:,2]<0.035)|(nxt[:,2]>1.2)
    outside = dist>0.7
    success = success & ~fallen & ~outside
    done = success|fallen|outside
    r = 8*(p1-p0)-0.015-1.8*wall-0.01*a.square().mean(-1)-0.015*(a-s[:,28:34]).square().mean(-1)
    return r+15*success.float()-8*(fallen|outside).float(),done,success
