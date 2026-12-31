"""Collect Newton transitions, fit contact-aware world model, optimize in imagination."""
import argparse
import copy
from pathlib import Path
import json
import math
import torch
from .terrain import DEFAULT_OBSTACLES, add_terrain_arguments, terrain_from_args, episode_seed, curriculum_yaw
from .replay_history import MapHistory
from .sim import DT, SnakeSim
from .control import CONTROL_VERSION
from .floor_contact import GROUND_GROUPS
from .training_stats import TrainingStats
from .reward_config import (REWARD_VERSION, RewardConfig, obstacle_count)
from .timing import DEFAULT_PHYSICS_HZ, physics_substeps
from .scan_config import OBSERVATION_VERSION, observation_spec, require_observation_version
from .learning import Terrain, Geometry, Actor, Critic, WorldModel, STATE, CONTACT, observe, reward, state_delta, update_ema, LEARNING_VERSION, require_learning_version


class Replay:
    def __init__(self, size, device, max_maps=64, seed=42):
        self.s = torch.empty((size, STATE), device=device)
        self.a = torch.empty((size, 6), device=device)
        self.n = torch.empty_like(self.s)
        self.f = torch.empty((size, CONTACT, 3), device=device)
        self.ground_force = torch.empty((size, GROUND_GROUPS), device=device)
        self.remaining = torch.empty(size, device=device)
        self.contact_age = torch.empty(size, dtype=torch.long, device=device)
        self.size = size
        self.history = MapHistory(size, max_maps, seed)
        self.next_id = torch.full((size + 1,), -1, dtype=torch.long, device=device)
        self.last_id = None
        self.last_round = None

    def push(self, s, a, n, f, ground_force, remaining, contact_age, done, indices, round_index, terrain):
        count = len(indices)
        if not count:
            return
        absolute = torch.arange(count, device=s.device) + self.history.total
        idx = absolute % self.size
        if self.last_id is None or self.last_round != round_index:
            self.last_id = torch.full((len(s),), -1, device=s.device, dtype=torch.long)
            self.last_round = round_index
        previous = self.last_id.index_select(0, indices)
        # Do not link a predecessor about to be overwritten by this write.
        valid = (previous >= max(0, self.history.total + count - self.size)) & (previous >= 0)
        self.next_id[torch.where(valid, previous % self.size, self.size)] = absolute
        self.next_id[idx] = -1
        self.last_id[indices] = torch.where(done.index_select(0, indices), -1, absolute)
        for dst, src in ((self.s, s), (self.a, a), (self.n, n), (self.f, f),
                         (self.ground_force, ground_force), (self.remaining, remaining), (self.contact_age, contact_age)):
            dst[idx] = src.index_select(0, indices)
        self.history.append(round_index, count, terrain)

    def sample_sequence(self, batch, window):
        span = self.history.choose()
        cursor = torch.randint(span.start, span.stop, (batch,), device=self.s.device)
        valid = torch.ones(batch, device=self.s.device, dtype=torch.bool)
        ids, masks = [], []
        for _ in range(window):
            ids.append(cursor % self.size)
            masks.append(valid)
            following = self.next_id[cursor % self.size]
            valid = valid & (following > cursor) & (following < span.stop)
            cursor = torch.where(valid, following, cursor)
        idx = torch.stack(ids)
        return (self.s[idx], self.a[idx], self.n[idx], self.f[idx],
                self.ground_force[idx], self.remaining[idx], self.contact_age[idx],
                torch.stack(masks), span.terrain)

    def sample(self, batch):
        span = self.history.choose()
        i = torch.randint(span.start, span.stop, (batch,), device=self.s.device) % self.size
        return self.s[i], self.a[i], self.n[i], self.f[i], self.ground_force[i], self.remaining[i], span.terrain, self.contact_age[i]


def optimize(loss,opt,params):
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite optimization loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10, error_if_nonfinite=True)
    opt.step()


def world_update(wm, optimizer, replay, batch, window, geom, fall_limit):
    states, actions, targets, forces, grounds, remaining, ages, mask, terrain = replay.sample_sequence(batch, window)
    with torch.no_grad():
        real = states[mask]
        real_targets = targets[mask]
        features = wm.inputs(real, actions[mask], terrain, geom,
                             remaining=remaining[mask], contact_fraction=ages[mask].float() / fall_limit)
        wm.in_norm.update(features)
        wm.delta_norm.update(state_delta(real, real_targets))
    pred = states[0]
    total = pred.new_zeros(3)
    denom = mask.sum().clamp_min(1)
    for t in range(window):
        pred = torch.where(mask[t, :, None], pred, states[t])
        pred, force, ground = wm(pred, actions[t], terrain, geom,
                                  remaining=remaining[t], contact_fraction=ages[t].float() / fall_limit)
        err = state_delta(targets[t], pred) / wm.delta_norm.std()
        state_loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err), reduction="none").mean(-1)
        force_loss = ((force - forces[t]) / 50).square().mean((-2, -1))
        ground_loss = ((ground - grounds[t]) / 50).square().mean(-1)
        losses = torch.stack((state_loss, force_loss, ground_loss))
        total = total + torch.where(mask[t][None], losses, 0.0).sum(-1)
    state_loss, force_loss, ground_loss = total / denom
    loss = state_loss + 0.25 * force_loss + 0.25 * ground_loss
    optimize(loss, optimizer, wm.parameters())
    return loss, state_loss, force_loss, ground_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--num_envs",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    add_terrain_arguments(p)
    p.add_argument("--obstacles", type=int, default=DEFAULT_OBSTACLES)
    p.add_argument("--physics_hz", type=int, default=DEFAULT_PHYSICS_HZ,
                   help="Physics frequency in Hz; must be a multiple of 50")
    p.add_argument("--fall_seconds", type=float, default=RewardConfig().fall_seconds,
                   help="Continuous shell-floor contact timeout in seconds")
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
    p.add_argument("--wm_window", type=int, default=8, help="Consecutive real transitions per world-model rollout")
    p.add_argument("--wm_batch", type=int, default=128, help="Parallel sequences per world-model update")
    p.add_argument("--wm_batches", type=int, default=2, help="World-model updates per iteration")
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--heading_start_deg", type=float, default=30.0)
    p.add_argument("--heading_curriculum_iters", type=int, default=10000)
    p.add_argument("--spawn_yaw_deg", type=float, default=180.0, help="Final allowed starting heading error")
    p.add_argument("--pitch_posture", type=float, default=RewardConfig().pitch_posture)
    p.add_argument("--pitch_velocity_ratio", type=float, default=RewardConfig().pitch_velocity_ratio,
                   help="Pitch velocity cost relative to pitch posture weight")
    p.add_argument("--joint_target_ratio", type=float, default=RewardConfig().joint_target_ratio,
                   help="Requested joint angle cost relative to the actual angle cost")
    p.add_argument("--track_roll_velocity", type=float, default=RewardConfig().track_roll_velocity)
    p.add_argument("--steering_posture", type=float, default=RewardConfig().steering_posture)
    p.add_argument("--buffer",type=int,default=200000)
    p.add_argument("--max_replay_maps",type=int,default=64)
    p.add_argument("--fixed_map",action="store_true",help="Use one fixed map for comparison")
    p.add_argument("--log_dir",default="logs/tgi_snake")
    p.add_argument("--resume")
    p.add_argument("--nconmax",type=int,default=256)
    p.add_argument("--njmax",type=int,default=1024)
    args = p.parse_args()
    if min(args.num_envs, args.iterations, args.warmup, args.collect_steps,
           args.episode_steps, args.batch, args.horizon, args.buffer, args.max_replay_maps,
           args.wm_window, args.wm_batch, args.wm_batches) < 1:
        p.error("Training counts must be positive")
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    if args.ckpt_every < 1:
        p.error("--ckpt_every must be a positive integer")
    if args.seed < 0 or args.obstacles < 0:
        p.error("Seed and obstacle count must be nonnegative")
    if not math.isfinite(args.fall_seconds) or args.fall_seconds <= 0:
        p.error("Fall timeout must be finite and positive")
    args.obstacles = obstacle_count(args.terrain_mode, args.obstacles)
    if args.obstacles == 0 and args.terrain_mode == "obstacles":
        args.terrain_mode = "corridor"
    try:
        terrain_from_args(args, args.seed)
    except ValueError as error:
        p.error(str(error))
    if not (0 <= args.heading_start_deg <= args.spawn_yaw_deg <= 180 and args.heading_curriculum_iters >= 0):
        p.error("Require 0 <= heading_start_deg <= spawn_yaw_deg <= 180 and nonnegative curriculum iterations")
    if not (0 <= args.ema_decay < 1) or not math.isfinite(args.pitch_posture) or args.pitch_posture < 0:
        p.error("Invalid EMA decay or pitch posture weight")
    if args.wm_window > args.episode_steps:
        p.error("wm_window must not exceed episode_steps")
    if not math.isfinite(args.pitch_velocity_ratio) or args.pitch_velocity_ratio < 0:
        p.error("Pitch velocity ratio must be finite and nonnegative")
    for name in ("track_roll_velocity", "steering_posture", "joint_target_ratio"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"{name} must be finite and nonnegative")
    config = RewardConfig(fall_seconds=args.fall_seconds, pitch_posture=args.pitch_posture,
                          pitch_velocity_ratio=args.pitch_velocity_ratio, joint_target_ratio=args.joint_target_ratio,
                          track_roll_velocity=args.track_roll_velocity, steering_posture=args.steering_posture)
    fall_limit = config.fall_limit(DT)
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
    actor,wm,critic = Actor().to(dev),WorldModel().to(dev),Critic().to(dev)
    ema = copy.deepcopy(actor).requires_grad_(False).eval()
    oa,ow,oc = [torch.optim.Adam(m.parameters(), lr=lr, foreach=True) for m,lr in ((actor,1e-4),(wm,3e-4),(critic,3e-4))]
    start = 0
    round_index = 0
    if args.resume:
        ck = torch.load(args.resume,map_location=dev,weights_only=True)
        if ck.get("control_version") != CONTROL_VERSION:
            raise ValueError("Checkpoint controller differs; start a new training run.")
        require_observation_version(ck)
        require_learning_version(ck)
        if ck.get("reward_version") != REWARD_VERSION:
            import warnings
            warnings.warn("Resuming a checkpoint trained with a different reward; "
                          "the policy and critic must adapt to the new objective.")
        actor.load_state_dict(ck["actor"])
        ema.load_state_dict(ck["actor_ema"])
        critic.load_state_dict(ck["critic"])
        oa.load_state_dict(ck["actor_opt"])
        oc.load_state_dict(ck["critic_opt"])
        start = ck["iteration"] + 1
        round_index = int(ck.get("round_index", -1)) + 1
        wm.load_state_dict(ck["world_model"])
        ow.load_state_dict(ck["wm_opt"])
        if int(ck.get("args", {}).get("physics_hz", DEFAULT_PHYSICS_HZ)) != args.physics_hz:
            import warnings
            warnings.warn("Physics frequency differs from checkpoint; dynamics must adapt.")
    (log/"config.json").write_text(json.dumps({**vars(args), "observation": observation_spec(),
                                                    "reward_version": REWARD_VERSION, "learning_version": LEARNING_VERSION, "reward": config.spec()}, indent=2))
    replay = Replay(max(args.buffer, args.num_envs), dev, args.max_replay_maps, args.seed)
    stats = TrainingStats(args.num_envs, dev)
    completed_iterations = start
    warming_up = True
    map_seed = None
    yaw_limit = args.spawn_yaw_deg
    sim = None
    terrain = None
    s = None
    active = None
    active_indices = None
    contact_age = None

    def new_round():
        nonlocal sim, terrain, s, active, map_seed, active_indices, contact_age, yaw_limit
        if sim is not None and args.fixed_map:
            s = sim.reset()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
            active_indices = torch.arange(args.num_envs, device=dev)
            contact_age = torch.zeros(args.num_envs, dtype=torch.long, device=dev)
            return
        if sim is not None:
            # Newton's compiled MJCF contains static walls. Rebuild only at
            # round boundaries instead of mutating backend collision buffers.
            sim.close()
            sim = None
        map_seed = args.seed if args.fixed_map else episode_seed(args.seed, round_index)
        yaw_limit = args.spawn_yaw_deg if args.fixed_map else curriculum_yaw(
            max(0, completed_iterations - args.model_only), args.heading_start_deg,
            args.spawn_yaw_deg, args.heading_curriculum_iters)
        corridor = terrain_from_args(args, map_seed, spawn_yaw_deg=yaw_limit)
        terrain = Terrain(corridor).to(dev)
        sim = SnakeSim(corridor, args.num_envs, dev, args.nconmax, args.njmax, physics_hz=args.physics_hz)
        s = sim.state()
        active = torch.ones(args.num_envs, dtype=torch.bool, device=dev)
        active_indices = torch.arange(args.num_envs, device=dev)
        contact_age = torch.zeros(args.num_envs, dtype=torch.long, device=dev)

    new_round()

    @torch.no_grad()
    def collect(steps, random=False):
        nonlocal s, active, round_index, active_indices, contact_age
        for _ in range(steps):
            remaining = (1 - sim.steps.float() / args.episode_steps).clamp(0, 1)
            observation = observe(s, terrain, geom, remaining, contact_age.float() / fall_limit)
            actor.norm.update(observation.index_select(0, active_indices))
            if random:
                a = torch.rand((args.num_envs, 6), device=dev)*2-1
                a[:, [0, 5]] = 0.55+0.35*a[:, [0, 5]]
                a[:, 1:5] *= 0.45
            else:
                a = (actor(observation) +
                     0.18*torch.randn((args.num_envs, 6), device=dev)).clamp(-1, 1)
            a = torch.where(active[:, None], a, 0.0)
            nxt, f = sim.step(a)
            remaining_seconds = (args.episode_steps - sim.steps).clamp_min(0).float() * DT
            result = reward(s, nxt, a, terrain, geom, f, config,
                            ground_force=sim.ground_force, contact_age=contact_age,
                            remaining_seconds=remaining_seconds)
            terminal = result.unsafe | result.success
            rewards = result.value
            done = result.done
            if not (torch.isfinite(nxt.index_select(0, active_indices)).all()
                    & torch.isfinite(f.index_select(0, active_indices)).all()
                    & torch.isfinite(sim.ground_force.index_select(0, active_indices)).all()):
                raise FloatingPointError("Non-finite Newton state")
            replay.push(s, a, nxt, f, sim.ground_force, remaining, contact_age, done, active_indices, round_index, terrain)
            stats.record_step(rewards, active, terminal, done, result.success, sim.steps,
                              result=result, goal_station=terrain.goal_station, progress_start=terrain.progress_start,
                              travel_delta=(nxt[:, :2] - s[:, :2]).norm(dim=-1),
                              goal_distance=(nxt[:, :2] - terrain.goal).norm(dim=-1),
                              abs_pitch_deg=torch.rad2deg(nxt[:, 18:22].index_select(1, geom.pitch_joint_indices).abs()).mean(-1))
            contact_age = result.contact_age
            active = active & ~done
            active_indices = active.nonzero(as_tuple=True)[0]
            if len(active_indices) == 0:
                phase = ("warmup" if warming_up else
                         "world_model_only" if completed_iterations < args.model_only else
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
                    spawn_yaw_deg=yaw_limit,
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

        # Critic statistics are copied once per collection batch.
        critic.norm.load_state_dict(actor.norm.state_dict())

    collect(args.warmup, start == 0)
    warming_up = False
    for it in range(start,args.iterations):
        collect(args.collect_steps,it<args.model_only)
        for _ in range(args.wm_batches):
            loss, state_loss, force_loss, ground_loss = world_update(
                wm, ow, replay, args.wm_batch, args.wm_window, geom, fall_limit)
            stats.record_world(loss, state_loss, force_loss, ground_loss)
        if it >= args.model_only:
            x, _, _, _, _, remaining, imag_terrain, imag_contact_age = replay.sample(args.batch)
            wm.requires_grad_(False)
            critic.requires_grad_(False)
            alive = torch.ones(len(x),device=dev)
            rs,vs,masks,continuations,obs = [],[],[],[],[]
            ob = observe(x, imag_terrain, geom, remaining, imag_contact_age.float() / fall_limit)
            for t in range(args.horizon):
                a = actor(ob)
                y, predicted_force, predicted_ground = wm(x, a, imag_terrain, geom, observation=ob)
                # Replay stores the pre-step normalized clock. Use the
                # post-step time in seconds, including an exact deadline.
                deadline = remaining <= 1 / args.episode_steps + 1e-7
                remaining = (remaining - 1 / args.episode_steps).clamp_min(0)
                remaining = torch.where(deadline, 0.0, remaining)
                result = reward(x, y, a, imag_terrain, geom, predicted_force, config,
                                ground_force=predicted_ground, contact_age=imag_contact_age,
                                remaining_seconds=remaining * args.episode_steps * DT)
                imag_contact_age = result.contact_age
                r = result.value
                done = result.done
                obs.append(ob)
                rs.append(r)
                masks.append(alive)
                alive = alive*(~done)
                continuations.append(alive)
                next_ob = observe(y, imag_terrain, geom, remaining, imag_contact_age.float() / fall_limit)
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
        update_ema(ema, actor, args.ema_decay if it >= args.model_only else 0.0)
        completed_iterations = it + 1
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            ck = dict(control_version=CONTROL_VERSION, learning_version=LEARNING_VERSION, observation_version=OBSERVATION_VERSION,
                      reward_version=REWARD_VERSION, reward_config=config.spec(),
                      observation=observation_spec(), iteration=it,round_index=round_index,actor=actor.state_dict(),actor_ema=ema.state_dict(),world_model=wm.state_dict(),critic=critic.state_dict(),
                      actor_opt=oa.state_dict(),wm_opt=ow.state_dict(),critic_opt=oc.state_dict(),args=vars(args))
            torch.save(ck,log/"latest.tmp")
            (log/"latest.tmp").replace(log/"latest.pt")
    if sim is not None:
        sim.close()


if __name__ == "__main__":
    main()
