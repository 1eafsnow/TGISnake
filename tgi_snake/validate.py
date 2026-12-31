"""Independent deterministic policy evaluation on unseen random corridors."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch

from .control import CONTROL_VERSION
from .scan_config import observation_spec, require_observation_version
from .learning import Actor, Geometry, Terrain, observe, reward, require_learning_version
from .sim import DT, SnakeSim
from .terrain import (DEFAULT_OBSTACLES, DEFAULT_ARENA_SIZE, DEFAULT_GOAL_MIN_DISTANCE,
                      DEFAULT_GOAL_MAX_DISTANCE, add_terrain_arguments, terrain_from_args, episode_seed)
from .reward_config import REWARD_VERSION, RewardConfig, obstacle_count, saved_reward_config
from .timing import DEFAULT_PHYSICS_HZ, physics_substeps


def summarize(rows):
    completed = [r for r in rows if r["result"] != "skipped"]
    successes = [r for r in completed if r["result"] == "success"]
    return {
        "attempted": len(rows),
        "completed": len(completed),
        "successes": len(successes),
        "success_rate": len(successes)/len(completed) if completed else 0.0,
        "mean_max_progress": float(np.mean([r["max_progress_fraction"] for r in completed])) if completed else 0.0,
        "mean_success_seconds": float(np.mean([r["seconds"] for r in successes])) if successes else None,
        "base_contact_episodes": sum(bool(r.get("base_contact")) for r in completed),
        "track_contact_episodes": sum(bool(r.get("track_contact")) for r in completed),
        "success_after_contact": sum(bool(r.get("base_contact") or r.get("track_contact")) for r in successes),
        "failures": {reason: sum(r["result"] == reason for r in rows)
                     for reason in ("timeout", "outside", "contact_timeout", "unsafe_height", "nonfinite", "skipped")},
    }


def save_report(path, args, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(
        {"config": vars(args), "observation": observation_spec(), "summary": summarize(rows), "episodes": rows},
        ensure_ascii=False, indent=2
    ), encoding="utf-8")
    tmp.replace(path)


def status_text(episode, args, seed, elapsed, progress, max_progress, corridor, state, rows, result=None, base_contact=False, track_contact=False, contact_seconds=0.0):
    stats = summarize(rows)
    total = corridor.goal_station-corridor.progress_start
    fraction = np.clip((progress-corridor.progress_start)/total, 0, 1)
    peak = np.clip((max_progress-corridor.progress_start)/total, 0, 1)
    result_text = {
        None: "运行中", "success": "成功", "timeout": "超时",
        "outside": "离开训练区域", "contact_timeout": "持续触地超时", "unsafe_height": "高度异常", "nonfinite": "仿真异常", "skipped": "手动跳过"
    }[result]
    return (
        f"**验证：** {episode+1}/{args.episodes} · {result_text}\n\n"
        f"**地图种子：** {seed} · 弯道 {len(corridor.headings)-1} 个\n\n"
        f"**时间：** {elapsed:.2f} / {args.episode_steps*DT:.2f} s\n\n"
        f"**当前进度：** {fraction:.1%} · 最远 {peak:.1%}\n\n"
        f"**目标距离：** {np.linalg.norm(state[:2] - corridor.goal):.2f} m · **目标朝向：** {np.rad2deg(corridor.goal_heading):+.1f}°\n\n"
        f"**连续触地：** {contact_seconds:.2f}/{args.fall_seconds:.2f} s\n\n"
        f"**实际履带转速：** {state[26]:.2f}, {state[27]:.2f} rad/s\n\n"
        f"**关节顺序：** 前俯仰 / 前转向 / 后俯仰 / 后转向\n\n"
        f"**实际关节角度（°）：** " + ", ".join(f"{x:+.1f}" for x in np.rad2deg(state[18:22])) + "\n\n" +
        f"**滤波关节目标（°）：** " + ", ".join(f"{x:+.1f}" for x in state[29:33] * 90.0) + "\n\n" +
        f"**成功率：** {stats['successes']}/{stats['completed']} "
        f"({stats['success_rate']:.1%})\n\n"
        f"**本轮碰撞体触地：** 机身/连杆 {'是' if base_contact else '否'} · 履带 {'是' if track_contact else '否'}（短时不终止）\n\n"
        f"超时 {stats['failures']['timeout']} · 越界 {stats['failures']['outside']} · "
        f"持续触地超时 {stats['failures']['contact_timeout']} · 高度异常 {stats['failures']['unsafe_height']}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--raw_actor", action="store_true", help="Use current Actor instead of EMA")
    p.add_argument("--spawn_yaw_deg", type=float, default=180.0, help="Evaluation starting heading error bound")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1000003, help="Independent validation seed stream")
    p.add_argument("--episodes", type=int, default=20)
    add_terrain_arguments(p, default_mode=None, inherit=True)
    p.add_argument("--obstacles", type=int, default=None)
    p.add_argument("--fall_seconds", type=float, default=None)
    p.add_argument("--episode_steps", type=int, default=None)
    p.add_argument("--physics_hz", type=int, default=None, help="Default: checkpoint frequency or 1000")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--hide_scan", action="store_true")
    p.add_argument("--scan_point_size", type=float, default=0.025)
    p.add_argument("--output", default="logs/validation/results.json")
    p.add_argument("--nconmax", type=int, default=256)
    p.add_argument("--njmax", type=int, default=1024)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--run_without_client", action="store_true")
    p.add_argument("--exit_on_finish", action="store_true")
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if checkpoint.get("control_version") != CONTROL_VERSION:
        raise ValueError("Checkpoint controller differs; use a checkpoint with matching controls.")
    require_observation_version(checkpoint)
    require_learning_version(checkpoint)
    train_cfg = checkpoint.get("args", {})
    if args.physics_hz is None:
        args.physics_hz = int(train_cfg.get("physics_hz", DEFAULT_PHYSICS_HZ))
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    saved_rewards = saved_reward_config(checkpoint)
    if args.terrain_mode is None:
        args.terrain_mode = train_cfg.get("terrain_mode", "open")
    if args.obstacles is None:
        saved_count = int(train_cfg.get("obstacles", DEFAULT_OBSTACLES))
        args.obstacles = saved_count
    if args.obstacles < 0:
        p.error("Obstacle count must be nonnegative")
    args.obstacles = obstacle_count(args.terrain_mode, args.obstacles)
    if args.obstacles == 0 and args.terrain_mode == "obstacles":
        args.terrain_mode = "corridor"
    for name, default in (("arena_size", DEFAULT_ARENA_SIZE), ("goal_min_distance", DEFAULT_GOAL_MIN_DISTANCE),
                          ("goal_max_distance", DEFAULT_GOAL_MAX_DISTANCE)):
        if getattr(args, name) is None:
            setattr(args, name, train_cfg.get(name, default))
    if args.fall_seconds is None:
        args.fall_seconds = float(saved_rewards.get("fall_seconds", RewardConfig().fall_seconds))
    if not math.isfinite(args.fall_seconds) or args.fall_seconds <= 0:
        p.error("Fall timeout must be finite and positive")
    config = RewardConfig(**{**saved_rewards, "fall_seconds": args.fall_seconds,
                             "joint_limit_threshold": RewardConfig().joint_limit_threshold})
    fall_limit = config.fall_limit(DT)
    if args.episode_steps is None:
        args.episode_steps = int(train_cfg.get("episode_steps", 3500))
    if args.episodes < 1 or args.episode_steps < 1 or args.fps <= 0 or args.scan_point_size <= 0 or args.seed < 0 or args.obstacles < 0:
        p.error("Invalid episode, seed, obstacle or FPS parameter")
    if not 0 <= args.spawn_yaw_deg <= 180:
        p.error("spawn_yaw_deg must be in [0, 180]")
    if args.seed == train_cfg.get("seed"):
        print("WARNING: validation base seed equals training seed; maps may overlap.", flush=True)
    actor = Actor().to(args.device).eval()
    actor.load_state_dict(checkpoint["actor" if args.raw_actor else "actor_ema"])
    actor.requires_grad_(False)
    geometry = Geometry().to(args.device).eval()
    rows = []
    output = Path(args.output)
    viewer = None
    if not args.headless:
        from .web_viewer import ValidationViewer
        viewer = ValidationViewer(args.host, args.port, args.hide_scan, args.scan_point_size)
        print(f"Validation webpage: http://<server-ip>:{args.port}", flush=True)
    try:
        for episode in range(args.episodes):
            seed = episode_seed(args.seed, episode)
            corridor = terrain_from_args(args, seed)
            terrain = Terrain(corridor).to(args.device)
            print(f"episode={episode+1}/{args.episodes} seed={seed} "
                  f"length={corridor.length:.2f}m", flush=True)
            sim = SnakeSim(corridor, 1, args.device, args.nconmax, args.njmax, physics_hz=args.physics_hz)
            try:
                s = sim.state()
                progress = max_progress = float(terrain.project(s[:, :2])[0][0])
                contact_age = torch.zeros(1, dtype=torch.long, device=args.device)
                max_contact_steps = 0
                age = 0
                total = corridor.goal_station - corridor.progress_start
                result = "timeout"
                base_contact = track_contact = False
                contact_steps = 0
                elapsed = 0.0
                terminal_state = s[0].cpu().numpy()
                if viewer:
                    viewer.skip.clear()
                    viewer.set_map(corridor, terrain, geometry)
                    viewer.update(sim, status_text(episode, args, seed, elapsed, progress,
                                                   max_progress, corridor, terminal_state, rows, base_contact=base_contact, track_contact=track_contact, contact_seconds=age * DT))
                deadline = time.monotonic()
                next_frame = deadline
                step = 0
                with torch.no_grad():
                    while step < args.episode_steps:
                        if viewer and viewer.skip.is_set():
                            result = "skipped"
                            break
                        if viewer and (viewer.pause.value or (
                            not args.run_without_client and not viewer.connected()
                        )):
                            if viewer.connected() and time.monotonic() >= next_frame:
                                viewer.update(sim, status_text(episode, args, seed, elapsed, progress,
                                                               max_progress, corridor, terminal_state, rows, base_contact=base_contact, track_contact=track_contact, contact_seconds=age * DT))
                                next_frame = time.monotonic() + 1/args.fps
                            time.sleep(0.05)
                            deadline = time.monotonic()
                            continue
                        a = actor(observe(s, terrain, geometry, torch.full_like(s[:, 0], 1 - step / args.episode_steps),
                                          contact_age.float() / fall_limit))
                        nxt, force = sim.step(a)
                        step += 1
                        elapsed = step*DT
                        if not (torch.isfinite(nxt).all() & torch.isfinite(force).all() & torch.isfinite(sim.ground_force).all()):
                            result = "nonfinite"
                            break
                        outcome = reward(s, nxt, a, terrain, geometry, force, config,
                                         ground_force=sim.ground_force, contact_age=contact_age,
                                         remaining_seconds=torch.full_like(s[:, 0], (args.episode_steps - step) * DT))
                        contact_age = outcome.contact_age
                        s = nxt
                        # Transfer the progress and terminal diagnostics once.
                        progress, success, base_fall, track_fall, outside, contact_timeout, unsafe, age = torch.stack((
                            outcome.progress[0], outcome.success[0], outcome.base_fall[0],
                            outcome.track_fall[0], outcome.outside[0], outcome.contact_timeout[0],
                            outcome.unsafe[0], contact_age[0],
                        )).tolist()
                        max_contact_steps = max(max_contact_steps, int(age))
                        max_progress = max(max_progress, progress)
                        base_contact |= bool(base_fall)
                        track_contact |= bool(track_fall)
                        contact_steps += int(bool(base_fall or track_fall))
                        if success or unsafe:
                            result = ("success" if success else "outside" if outside
                                      else "contact_timeout" if contact_timeout else "unsafe_height")
                            break
                        if viewer:
                            now = time.monotonic()
                            if viewer.connected() and now >= next_frame:
                                terminal_state = s[0].cpu().numpy()
                                viewer.update(sim, status_text(episode, args, seed, elapsed,
                                                               progress, max_progress, corridor,
                                                               terminal_state, rows, base_contact=base_contact, track_contact=track_contact, contact_seconds=age * DT))
                                next_frame = now+1/args.fps
                            deadline = max(deadline+DT, time.monotonic())
                            time.sleep(max(0.0, deadline-time.monotonic()))
                if result != "nonfinite":
                    terminal_state = s[0].cpu().numpy()
                row = {
                    "episode": episode+1, "seed": seed, "result": result,
                    "seconds": elapsed, "steps": step, "corridor_length_m": corridor.length,
                    "bends": len(corridor.headings)-1,
                    "goal_distance_m": float(np.linalg.norm(terminal_state[:2] - corridor.goal)),
                    "max_contact_seconds": max_contact_steps * DT,
                    "goal_heading_rad": corridor.goal_heading,
                    "terrain_mode": args.terrain_mode,
                    "base_contact": base_contact, "track_contact": track_contact,
                    "contact_steps": contact_steps,
                    "final_progress_fraction": float(np.clip((progress-corridor.progress_start)/total, 0, 1)),
                    "max_progress_fraction": float(np.clip((max_progress-corridor.progress_start)/total, 0, 1)),
                }
                rows.append(row)
                save_report(output, args, rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if viewer:
                    message = status_text(episode, args, seed, elapsed, progress, max_progress,
                                          corridor, terminal_state, rows, result, base_contact, track_contact, age * DT)
                    if result != "nonfinite":
                        viewer.update(sim, message)
                    else:
                        viewer.info.content = message
                    if viewer.connected():
                        time.sleep(1.0)
            finally:
                sim.close()
                del sim
                del terrain
    except KeyboardInterrupt:
        print("Validation interrupted.", flush=True)
        return
    finally:
        save_report(output, args, rows)
    summary = summarize(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Report: {output}", flush=True)
    if viewer and not args.exit_on_finish:
        viewer.info.content = message + "\n\n**验证已完成，结果已保存。**"
        print("Web viewer stays open. Press Ctrl+C to exit.", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
