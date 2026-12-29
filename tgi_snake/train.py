"""Collect Newton transitions, fit contact-aware world model, optimize in imagination."""
import argparse
from pathlib import Path
import json
import torch
from .terrain import Corridor, episode_seed
from .replay_history import MapHistory
from .sim import SnakeSim
from .control import CONTROL_VERSION
from .scan_config import OBSERVATION_VERSION, observation_spec, require_observation_version
from .learning import Terrain, Geometry, Actor, WorldModel, mlp, OBS, STATE, CONTACT, observe, reward


class Replay:
    def __init__(self, size, device, max_maps=64, seed=42):
        self.s = torch.empty((size, STATE), device=device)
        self.a = torch.empty((size, 6), device=device)
        self.n = torch.empty_like(self.s)
        self.f = torch.empty((size, CONTACT, 3), device=device)
        self.size = size
        self.history = MapHistory(size, max_maps, seed)

    def push(self, s, a, n, f, round_index, terrain):
        if not len(s):
            return
        idx = (torch.arange(len(s), device=s.device) + self.history.total) % self.size
        for dst, src in ((self.s, s), (self.a, a), (self.n, n), (self.f, f)):
            dst[idx] = src
        self.history.append(round_index, len(s), terrain)

    def sample(self, batch):
        span = self.history.choose()
        i = torch.randint(span.start, span.stop, (batch,), device=self.s.device) % self.size
        return self.s[i], self.a[i], self.n[i], self.f[i], span.terrain


def optimize(loss,opt,params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,10)
    opt.step()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--num_envs",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--obstacles",type=int,default=12)
    p.add_argument("--iterations",type=int,default=30000)
    p.add_argument("--ckpt_every", type=int, default=100,
                   help="Save latest.pt every N completed iterations (always save the final iteration)")
    p.add_argument("--warmup",type=int,default=300)
    p.add_argument("--model_only",type=int,default=300)
    p.add_argument("--collect_steps",type=int,default=8)
    p.add_argument("--episode_steps",type=int,default=3500)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--horizon",type=int,default=16)
    p.add_argument("--buffer",type=int,default=200000)
    p.add_argument("--max_replay_maps",type=int,default=64)
    p.add_argument("--fixed_map",action="store_true",help="Use one fixed map for comparison")
    p.add_argument("--log_dir",default="logs/tgi_snake")
    p.add_argument("--resume")
    p.add_argument("--nconmax",type=int,default=256)
    p.add_argument("--njmax",type=int,default=1024)
    args = p.parse_args()
    if min(args.num_envs, args.iterations, args.warmup, args.collect_steps,
           args.episode_steps, args.batch, args.horizon, args.buffer, args.max_replay_maps) < 1:
        p.error("Training counts must be positive")
    if args.ckpt_every < 1:
        p.error("--ckpt_every must be a positive integer")
    if args.seed < 0 or args.obstacles < 0:
        p.error("Seed and obstacle count must be nonnegative")
    torch.manual_seed(args.seed)
    dev = args.device
    log = Path(args.log_dir)
    log.mkdir(parents=True,exist_ok=True)
    geom = Geometry().to(dev)
    actor,wm,critic = Actor().to(dev),WorldModel().to(dev),mlp(OBS,1).to(dev)
    oa,ow,oc = [torch.optim.Adam(m.parameters(),lr=lr) for m,lr in ((actor,1e-4),(wm,3e-4),(critic,3e-4))]
    start = 0
    round_index = 0
    if args.resume:
        ck = torch.load(args.resume,map_location=dev,weights_only=True)
        if ck.get("control_version") != CONTROL_VERSION:
            raise ValueError("Checkpoint controller differs; start a new training run.")
        require_observation_version(ck)
        for key,m in (("actor",actor),("world_model",wm),("critic",critic)):
            m.load_state_dict(ck[key])
        for o,k in ((oa,"actor_opt"),(ow,"wm_opt"),(oc,"critic_opt")):
            o.load_state_dict(ck[k])
        start = ck["iteration"]+1
        round_index = int(ck.get("round_index", -1)) + 1
    (log/"config.json").write_text(json.dumps({**vars(args), "observation": observation_spec()}, indent=2))
    replay = Replay(max(args.buffer, args.num_envs), dev, args.max_replay_maps, args.seed)
    episodes = successes = 0
    sim = None
    terrain = None
    s = None
    active = None

    def new_round():
        nonlocal sim, terrain, s, active
        if sim is not None and args.fixed_map:
            s = sim.reset()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
            print(f"round={round_index} map_seed={args.seed} (fixed)", flush=True)
            return
        if sim is not None:
            # Newton's compiled MJCF contains static walls. Rebuild only at
            # round boundaries instead of mutating backend collision buffers.
            sim.close()
            sim = None
        map_seed = args.seed if args.fixed_map else episode_seed(args.seed, round_index)
        corridor = Corridor(map_seed, args.obstacles)
        terrain = Terrain(corridor).to(dev)
        sim = SnakeSim(corridor, args.num_envs, dev, args.nconmax, args.njmax)
        s = sim.state()
        active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
        print(f"round={round_index} map_seed={map_seed} length={corridor.length:.2f}m "
              f"bends={len(corridor.headings)-1}", flush=True)

    new_round()

    @torch.no_grad()
    def collect(steps, random=False):
        nonlocal s, episodes, successes, active, round_index
        for _ in range(steps):
            if random:
                a = torch.rand((args.num_envs, 6), device=dev)*2-1
                a[:, [0, 5]] = 0.55+0.35*a[:, [0, 5]]
                a[:, 1:5] *= 0.45
            else:
                a = (actor(observe(s, terrain, geom)) +
                     0.18*torch.randn((args.num_envs, 6), device=dev)).clamp(-1, 1)
            a = torch.where(active[:, None], a, 0.0)
            nxt, f = sim.step(a)
            _, done, success = reward(s, nxt, a, terrain, geom)
            done = done | (sim.steps >= args.episode_steps)
            if not torch.isfinite(nxt[active]).all():
                raise FloatingPointError("Non-finite Newton state")
            replay.push(s[active], a[active], nxt[active], f[active], round_index, terrain)
            episodes += int((done & active).sum())
            successes += int((success & done & active).sum())
            active = active & ~done
            if not active.any():
                round_index += 1
                new_round()
            else:
                # Completed lanes do not begin additional episodes on the old
                # map; reset their state to avoid instability while waiting.
                s = sim.reset(~active) if not active.all() else nxt

    collect(args.warmup,True)
    for it in range(start,args.iterations):
        collect(args.collect_steps,it<args.model_only)
        for _ in range(2):
            x,a,y,f,model_terrain = replay.sample(args.batch)
            pred,force = wm(x,a,model_terrain,geom)
            loss = (pred-y).square().mean()+0.25*((force-f)/50).square().mean()
            optimize(loss,ow,wm.parameters())
        if it>=args.model_only:
            x,_,_,_,imag_terrain = replay.sample(args.batch)
            wm.requires_grad_(False)
            critic.requires_grad_(False)
            alive = torch.ones(len(x),device=dev)
            rs,vs,masks,continuations,obs = [],[],[],[],[]
            for t in range(args.horizon):
                ob = observe(x,imag_terrain,geom)
                a = actor(ob)
                y,_ = wm(x,a,imag_terrain,geom)
                r,done,_ = reward(x,y,a,imag_terrain,geom)
                obs.append(ob)
                rs.append(r)
                masks.append(alive)
                alive = alive*(~done)
                continuations.append(alive)
                vs.append(critic(observe(y,imag_terrain,geom)).squeeze(-1)*alive)
                x = torch.where(alive[:,None].bool(),y,x)
            ret = vs[-1]
            targets = []
            for t in reversed(range(args.horizon)):
                ret = rs[t]*masks[t]+0.99*(0.95*ret+0.05*vs[t])*continuations[t]
                targets.insert(0,ret)
            optimize(-targets[0].mean(),oa,actor.parameters())
            wm.requires_grad_(True)
            critic.requires_grad_(True)
            mask = torch.cat(masks).bool()
            xx = torch.cat([v.detach() for v in obs])[mask]
            yy = torch.cat([v.detach() for v in targets])[mask]
            optimize((critic(xx).squeeze(-1)-yy).square().mean(),oc,critic.parameters())
        if it%10==0:
            print(f"iter={it} wm={loss.item():.5f} episodes={episodes} success={successes/max(1,episodes):.3f}",flush=True)
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            ck = dict(control_version=CONTROL_VERSION, observation_version=OBSERVATION_VERSION,
                      observation=observation_spec(), iteration=it,round_index=round_index,actor=actor.state_dict(),world_model=wm.state_dict(),critic=critic.state_dict(),
                      actor_opt=oa.state_dict(),wm_opt=ow.state_dict(),critic_opt=oc.state_dict(),args=vars(args))
            torch.save(ck,log/"latest.tmp")
            (log/"latest.tmp").replace(log/"latest.pt")
    if sim is not None:
        sim.close()


if __name__ == "__main__":
    main()
