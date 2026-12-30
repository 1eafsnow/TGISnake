"""Collect Newton transitions, fit contact-aware world model, optimize in imagination."""
import argparse
from pathlib import Path
import json
import math
import torch
from .terrain import Corridor, episode_seed
from .replay_history import MapHistory
from .sim import DT, SnakeSim
from .control import CONTROL_VERSION
from .training_stats import TrainingStats
from .reward_config import (REWARD_VERSION, RewardConfig, advance_stall, obstacle_count,
                            WALL_LABEL_SCALE, WALL_LOSS_WEIGHT)
from .timing import DEFAULT_PHYSICS_HZ, physics_substeps
from .scan_config import OBSERVATION_VERSION, observation_spec, require_observation_version
from .learning import Terrain, Geometry, Actor, WorldModel, mlp, OBS, STATE, CONTACT, observe, reward


class Replay:
    def __init__(self, size, device, max_maps=64, seed=42):
        self.s = torch.empty((size, STATE), device=device)
        self.a = torch.empty((size, 6), device=device)
        self.n = torch.empty_like(self.s)
        self.f = torch.empty((size, CONTACT, 3), device=device)
        self.wall_force = torch.empty(size, device=device)
        self.stall_reference = torch.empty(size, device=device)
        self.stall_age = torch.empty(size, dtype=torch.long, device=device)
        self.size = size
        self.history = MapHistory(size, max_maps, seed)

    def push(self, s, a, n, f, wall_force, ref, age, indices, round_index, terrain):
        count = len(indices)
        if not count:
            return
        idx = (torch.arange(count, device=s.device) + self.history.total) % self.size
        for dst, src in ((self.s, s), (self.a, a), (self.n, n), (self.f, f),
                         (self.wall_force, wall_force), (self.stall_reference, ref), (self.stall_age, age)):
            dst[idx] = src.index_select(0, indices)
        self.history.append(round_index, count, terrain)

    def sample(self, batch):
        span = self.history.choose()
        i = torch.randint(span.start, span.stop, (batch,), device=self.s.device) % self.size
        return self.s[i], self.a[i], self.n[i], self.f[i], self.wall_force[i], span.terrain, self.stall_reference[i], self.stall_age[i]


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
    p.add_argument("--terrain_mode", choices=("obstacles", "corridor"), default="obstacles",
                   help="Random obstacles or curved corridor with no obstacles")
    p.add_argument("--obstacles", type=int, default=12)
    p.add_argument("--physics_hz", type=int, default=DEFAULT_PHYSICS_HZ,
                   help="Physics frequency in Hz; must be a multiple of 50")
    p.add_argument("--wall_warmup", type=int, default=100,
                   help="World-model-only iterations after loading an old model without wall-force head")
    p.add_argument("--stall_seconds", type=float, default=10.0)
    p.add_argument("--stall_distance", type=float, default=0.10)
    p.add_argument("--fast_matmul", action="store_true",
                   help="Allow reduced-precision float32 matrix multiplication in learning and FK")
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
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    if args.wall_warmup < 0:
        p.error("--wall_warmup must be nonnegative")
    if args.ckpt_every < 1:
        p.error("--ckpt_every must be a positive integer")
    if args.seed < 0 or args.obstacles < 0:
        p.error("Seed and obstacle count must be nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.stall_seconds, args.stall_distance)):
        p.error("Stall time and distance must be finite and positive")
    args.obstacles = obstacle_count(args.terrain_mode, args.obstacles)
    if args.obstacles == 0:
        args.terrain_mode = "corridor"
    config = RewardConfig(stall_seconds=args.stall_seconds, stall_distance=args.stall_distance)
    if args.fast_matmul:
        torch.set_float32_matmul_precision("high")
    # Suppress routine Warp initialization/module-load messages, not warnings.
    import warp as wp
    if hasattr(wp, "LOG_WARNING") and hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    torch.manual_seed(args.seed)
    dev = args.device
    log = Path(args.log_dir)
    log.mkdir(parents=True,exist_ok=True)
    geom = Geometry().to(dev)
    actor,wm,critic = Actor().to(dev),WorldModel().to(dev),mlp(OBS,1).to(dev)
    oa,ow,oc = [torch.optim.Adam(m.parameters(), lr=lr, foreach=True) for m,lr in ((actor,1e-4),(wm,3e-4),(critic,3e-4))]
    start = 0
    round_index = 0
    wall_ready_iteration = 0
    if args.resume:
        ck = torch.load(args.resume,map_location=dev,weights_only=True)
        if ck.get("control_version") != CONTROL_VERSION:
            raise ValueError("Checkpoint controller differs; start a new training run.")
        require_observation_version(ck)
        if ck.get("reward_version") != REWARD_VERSION:
            import warnings
            warnings.warn("Resuming a checkpoint trained with a different reward; "
                          "the policy and critic must adapt to the new objective.")
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        oa.load_state_dict(ck["actor_opt"])
        oc.load_state_dict(ck["critic_opt"])
        start = ck["iteration"] + 1
        round_index = int(ck.get("round_index", -1)) + 1
        missing = wm.load_state_dict(ck["world_model"], strict=False)
        old_head = set(missing.missing_keys) == {"wall_contact.weight", "wall_contact.bias"}
        if missing.unexpected_keys or (missing.missing_keys and not old_head):
            raise ValueError(f"Incompatible world-model checkpoint: {missing}")
        if old_head:
            import warnings
            wall_ready_iteration = start + args.wall_warmup
            # Old Adam state has fewer parameters, so keep trained weights but
            # rebuild only the world-model optimizer for the additional head.
            warnings.warn("Old world model lacks wall-force head; world-model Adam "
                          "reinitialized, actor/critic updates temporarily paused.")
        else:
            ow.load_state_dict(ck["wm_opt"])
            wall_ready_iteration = int(ck.get("wall_ready_iteration", 0))
        if int(ck.get("args", {}).get("physics_hz", DEFAULT_PHYSICS_HZ)) != args.physics_hz:
            import warnings
            warnings.warn("Physics frequency differs from checkpoint; dynamics must adapt.")
    (log/"config.json").write_text(json.dumps({**vars(args), "observation": observation_spec(),
                                                    "reward_version": REWARD_VERSION, "reward": config.spec()}, indent=2))
    replay = Replay(max(args.buffer, args.num_envs), dev, args.max_replay_maps, args.seed)
    stats = TrainingStats(args.num_envs, dev)
    completed_iterations = start
    warming_up = True
    map_seed = None
    sim = None
    terrain = None
    s = None
    active = None
    active_indices = None
    stall_ref = None
    stall_age = None

    def new_round():
        nonlocal sim, terrain, s, active, map_seed, active_indices, stall_ref, stall_age
        if sim is not None and args.fixed_map:
            s = sim.reset()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
            active_indices = torch.arange(args.num_envs, device=dev)
            stall_ref, _ = terrain.project(s[:, :2])
            stall_age = torch.zeros(args.num_envs, dtype=torch.long, device=dev)
            return
        if sim is not None:
            # Newton's compiled MJCF contains static walls. Rebuild only at
            # round boundaries instead of mutating backend collision buffers.
            sim.close()
            sim = None
        map_seed = args.seed if args.fixed_map else episode_seed(args.seed, round_index)
        corridor = Corridor(map_seed, args.obstacles)
        terrain = Terrain(corridor).to(dev)
        sim = SnakeSim(corridor, args.num_envs, dev, args.nconmax, args.njmax, physics_hz=args.physics_hz)
        s = sim.state()
        active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
        active_indices = torch.arange(args.num_envs, device=dev)
        stall_ref, _ = terrain.project(s[:, :2])
        stall_age = torch.zeros(args.num_envs, dtype=torch.long, device=dev)

    new_round()

    @torch.no_grad()
    def collect(steps, random=False):
        nonlocal s, active, round_index, active_indices, stall_ref, stall_age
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
            wall_force = sim.wall_force
            result = reward(s, nxt, a, terrain, geom, f, config, wall_force=wall_force)
            next_ref, next_age, stuck = advance_stall(
                torch, result.progress, stall_ref, stall_age, result.done, config, DT
            )
            terminal = result.done | stuck
            rewards = result.value - config.stall_penalty * stuck.float()
            done = terminal | (sim.steps >= args.episode_steps)
            if not (torch.isfinite(nxt.index_select(0, active_indices)).all()
                    & torch.isfinite(f.index_select(0, active_indices)).all()
                    & torch.isfinite(wall_force.index_select(0, active_indices)).all()):
                raise FloatingPointError("Non-finite Newton state")
            replay.push(s, a, nxt, f, wall_force, stall_ref, stall_age, active_indices, round_index, terrain)
            stats.record_step(rewards, active, terminal, done, result.success, sim.steps,
                              result=result, stuck=stuck, goal_station=terrain.goal_station, wall_force=wall_force)
            stall_ref, stall_age = next_ref, next_age
            active = active & ~done
            active_indices = active.nonzero(as_tuple=True)[0]
            if len(active_indices) == 0:
                phase = ("warmup" if warming_up else
                         "world_model_only" if completed_iterations < args.model_only else
                         "wall_model_warmup" if completed_iterations < wall_ready_iteration else
                         "actor_critic")
                print(stats.finish_round(
                    replay.history,
                    round_index=round_index,
                    map_seed=map_seed,
                    length=sim.corridor.length,
                    bends=len(sim.corridor.headings) - 1,
                    fixed_map=args.fixed_map,
                    terrain_mode=args.terrain_mode,
                    physics_hz=args.physics_hz,
                    iteration=completed_iterations,
                    iterations=args.iterations,
                    phase=phase,
                ), flush=True)
                round_index += 1
                new_round()
            else:
                # Completed lanes do not begin additional episodes on the old
                # map; reset their state to avoid instability while waiting.
                s = sim.reset(~active) if len(active_indices) < args.num_envs else nxt

    collect(args.warmup, True)
    warming_up = False
    for it in range(start,args.iterations):
        collect(args.collect_steps,it<args.model_only)
        for _ in range(2):
            x, a, y, f, wall_labels, model_terrain, _, _ = replay.sample(args.batch)
            pred, force, wall_prediction = wm(x, a, model_terrain, geom)
            state_loss = (pred - y).square().mean()
            force_loss = ((force - f) / 50).square().mean()
            wall_loss = ((wall_prediction - wall_labels) / WALL_LABEL_SCALE).square().mean()
            loss = state_loss + 0.25 * force_loss + WALL_LOSS_WEIGHT * wall_loss
            optimize(loss, ow, wm.parameters())
            stats.record_world(loss, state_loss, force_loss, wall_loss)
        if it >= max(args.model_only, wall_ready_iteration):
            x, _, _, _, _, imag_terrain, imag_ref, imag_age = replay.sample(args.batch)
            wm.requires_grad_(False)
            critic.requires_grad_(False)
            alive = torch.ones(len(x),device=dev)
            rs,vs,masks,continuations,obs = [],[],[],[],[]
            ob = observe(x, imag_terrain, geom)
            for t in range(args.horizon):
                a = actor(ob)
                y, predicted_force, predicted_wall = wm(x, a, imag_terrain, geom, observation=ob)
                result = reward(x, y, a, imag_terrain, geom, predicted_force, config, wall_force=predicted_wall)
                imag_ref, imag_age, stuck = advance_stall(
                    torch, result.progress, imag_ref, imag_age, result.done, config, DT
                )
                r = result.value - config.stall_penalty * stuck.float()
                done = result.done | stuck
                obs.append(ob)
                rs.append(r)
                masks.append(alive)
                alive = alive*(~done)
                continuations.append(alive)
                next_ob = observe(y, imag_terrain, geom)
                vs.append(critic(next_ob).squeeze(-1) * alive)
                x = torch.where(alive[:, None].bool(), y, x)
                ob = torch.where(alive[:, None].bool(), next_ob, ob)
            ret = vs[-1]
            targets = []
            for t in reversed(range(args.horizon)):
                ret = rs[t]*masks[t]+0.99*(0.95*ret+0.05*vs[t])*continuations[t]
                targets.insert(0,ret)
            actor_loss = -targets[0].mean()
            optimize(actor_loss, oa, actor.parameters())
            stats.record_actor(actor_loss)
            wm.requires_grad_(True)
            critic.requires_grad_(True)
            indices = torch.cat(masks).nonzero(as_tuple=True)[0]
            xx = torch.cat([v.detach() for v in obs]).index_select(0, indices)
            yy = torch.cat([v.detach() for v in targets]).index_select(0, indices)
            critic_loss = (critic(xx).squeeze(-1) - yy).square().mean()
            optimize(critic_loss, oc, critic.parameters())
            stats.record_critic(critic_loss)
        completed_iterations = it + 1
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            ck = dict(control_version=CONTROL_VERSION, observation_version=OBSERVATION_VERSION,
                      reward_version=REWARD_VERSION, reward_config=config.spec(),
                      wall_ready_iteration=wall_ready_iteration,
                      observation=observation_spec(), iteration=it,round_index=round_index,actor=actor.state_dict(),world_model=wm.state_dict(),critic=critic.state_dict(),
                      actor_opt=oa.state_dict(),wm_opt=ow.state_dict(),critic_opt=oc.state_dict(),args=vars(args))
            torch.save(ck,log/"latest.tmp")
            (log/"latest.tmp").replace(log/"latest.pt")
    if sim is not None:
        sim.close()


if __name__ == "__main__":
    main()
