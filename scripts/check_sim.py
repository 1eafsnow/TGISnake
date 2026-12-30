"""GPU sanity check: both positive belt targets must propel along corridor +X."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tgi_snake.terrain import Corridor
from tgi_snake.sim import SnakeSim
from tgi_snake.control import TRACK_SPEED_LIMIT
import torch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--num_envs",type=int,default=1)
    p.add_argument("--physics_hz", type=int, default=1000)
    args = p.parse_args()
    sim = SnakeSim(Corridor(42,0),args.num_envs,args.device,physics_hz=args.physics_hz)
    start = sim.state()[:,0].clone()
    action = torch.zeros((args.num_envs,6),device=args.device)
    action[:,[0,5]] = 6/TRACK_SPEED_LIMIT
    for _ in range(100):
        state,force = sim.step(action)
    dx = state[:,0]-start
    print("Forward displacement [m]:",dx.cpu().tolist())
    print("Actual belt velocities [rad/s]:",state[:,26:28].cpu().tolist())
    print("Mean contact force [N]:",force.norm(dim=-1).sum(-1).cpu().tolist())
    print("Mean robot-wall contact force [N]:", sim.wall_force.cpu().tolist())
    if not torch.isfinite(state).all() or not (dx>0.04).all():
        raise RuntimeError("Forward propulsion did not pass; check the installed surfacevel support and contact mapping.")
    print("PASS: positive front/rear targets propel the robot forward.")
