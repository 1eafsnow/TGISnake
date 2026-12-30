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
from .learning import Actor, Geometry, Terrain, observe, reward
from .sim import DT, SnakeSim
from .terrain import Corridor, episode_seed
from .reward_config import REWARD_VERSION, RewardConfig, advance_stall, obstacle_count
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
        "failures": {reason: sum(r["result"] == reason for r in rows)
                     for reason in ("timeout", "fall", "track_fall", "outside", "stuck", "nonfinite", "skipped")},
    }


def save_report(path, args, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(
        {"config": vars(args), "observation": observation_spec(), "summary": summarize(rows), "episodes": rows},
        ensure_ascii=False, indent=2
    ), encoding="utf-8")
    tmp.replace(path)


def status_text(episode, args, seed, elapsed, progress, max_progress, corridor, state, rows, result=None):
    stats = summarize(rows)
    total = corridor.goal_station-1.15
    fraction = np.clip((progress-1.15)/total, 0, 1)
    peak = np.clip((max_progress-1.15)/total, 0, 1)
    result_text = {
        None: "运行中", "success": "成功", "timeout": "超时", "fall": "翻倒",
        "outside": "离开通道", "track_fall": "履带侧翻", "stuck": "停滞", "nonfinite": "仿真异常", "skipped": "手动跳过"
    }[result]
    return (
        f"**验证：** {episode+1}/{args.episodes} · {result_text}\n\n"
        f"**地图种子：** {seed} · 弯道 {len(corridor.headings)-1} 个\n\n"
        f"**时间：** {elapsed:.2f} / {args.episode_steps*DT:.2f} s\n\n"
        f"**当前进度：** {fraction:.1%} · 最远 {peak:.1%}\n\n"
        f"**实际履带转速：** {state[26]:.2f}, {state[27]:.2f} rad/s\n\n"
        f"**成功率：** {stats['successes']}/{stats['completed']} "
        f"({stats['success_rate']:.1%})\n\n"
        f"超时 {stats['failures']['timeout']} · 翻倒 {stats['failures']['fall']} · "
        f"履带侧翻 {stats['failures']['track_fall']} · 越界 {stats['failures']['outside']} · "
        f"停滞 {stats['failures']['stuck']}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1000003, help="Independent validation seed stream")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--terrain_mode", choices=("obstacles", "corridor"), default=None)
    p.add_argument("--obstacles", type=int, default=None)
    p.add_argument("--stall_seconds", type=float, default=None)
    p.add_argument("--stall_distance", type=float, default=None)
    p.add_argument("--episode_steps", type=int, default=None)
    p.add_argument("--physics_hz", type=int, default=None, help="Default: checkpoint frequency or 1000")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--hide_scan", action="store_true")
    p.add_argument("--scan_point_size", type=float, default=0.045)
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
    train_cfg = checkpoint.get("args", {})
    if args.physics_hz is None:
        args.physics_hz = int(train_cfg.get("physics_hz", DEFAULT_PHYSICS_HZ))
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    saved_rewards = checkpoint.get("reward_config", {})
    if args.terrain_mode is None:
        args.terrain_mode = train_cfg.get("terrain_mode", "obstacles" if train_cfg.get("obstacles", 12) else "corridor")
    if args.obstacles is None:
        saved_count = int(train_cfg.get("obstacles", 12))
        args.obstacles = saved_count if saved_count > 0 or args.terrain_mode == "corridor" else 12
    if args.obstacles < 0:
        p.error("Obstacle count must be nonnegative")
    args.obstacles = obstacle_count(args.terrain_mode, args.obstacles)
    if args.obstacles == 0:
        args.terrain_mode = "corridor"
    if args.stall_seconds is None:
        args.stall_seconds = float(saved_rewards.get("stall_seconds", 10.0))
    if args.stall_distance is None:
        args.stall_distance = float(saved_rewards.get("stall_distance", 0.10))
    if not all(math.isfinite(v) and v > 0 for v in (args.stall_seconds, args.stall_distance)):
        p.error("Stall parameters must be finite and positive")
    config = RewardConfig(**{**saved_rewards, "stall_seconds": args.stall_seconds,
                             "stall_distance": args.stall_distance})
    if checkpoint.get("reward_version") != REWARD_VERSION:
        print("WARNING: checkpoint predates the new reward; evaluation uses the new terminal conditions.", flush=True)
    if args.episode_steps is None:
        args.episode_steps = int(train_cfg.get("episode_steps", 3500))
    if args.episodes < 1 or args.episode_steps < 1 or args.fps <= 0 or args.scan_point_size <= 0 or args.seed < 0 or args.obstacles < 0:
        p.error("Invalid episode, seed, obstacle or FPS parameter")
    if args.seed == train_cfg.get("seed"):
        print("WARNING: validation base seed equals training seed; maps may overlap.", flush=True)
    actor = Actor().to(args.device).eval()
    actor.load_state_dict(checkpoint["actor"])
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
            corridor = Corridor(seed, args.obstacles)
            terrain = Terrain(corridor).to(args.device)
            print(f"episode={episode+1}/{args.episodes} seed={seed} "
                  f"length={corridor.length:.2f}m", flush=True)
            sim = SnakeSim(corridor, 1, args.device, args.nconmax, args.njmax, physics_hz=args.physics_hz)
            try:
                s = sim.state()
                stall_ref, _ = terrain.project(s[:, :2])
                stall_age = torch.zeros(1, dtype=torch.long, device=args.device)
                progress = max_progress = float(stall_ref[0])
                total = corridor.goal_station - 1.15
                result = "timeout"
                wall_force_sum = 0.0
                wall_force_peak = 0.0
                wall_force_samples = 0
                elapsed = 0.0
                terminal_state = s[0].cpu().numpy()
                if viewer:
                    viewer.skip.clear()
                    viewer.set_map(corridor, terrain, geometry)
                    viewer.update(sim, status_text(episode, args, seed, elapsed, progress,
                                                   max_progress, corridor, terminal_state, rows))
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
                                                               max_progress, corridor, terminal_state, rows))
                                next_frame = time.monotonic() + 1/args.fps
                            time.sleep(0.05)
                            deadline = time.monotonic()
                            continue
                        a = actor(observe(s, terrain, geometry))
                        nxt, force = sim.step(a)
                        step += 1
                        elapsed = step*DT
                        if not torch.isfinite(nxt).all():
                            result = "nonfinite"
                            break
                        outcome = reward(s, nxt, a, terrain, geometry, force, config, wall_force=sim.wall_force)
                        stall_ref, stall_age, stuck = advance_stall(
                            torch, outcome.progress, stall_ref, stall_age, outcome.done, config, DT
                        )
                        s = nxt
                        # Transfer the progress and terminal diagnostics once.
                        progress, success, base_fall, track_fall, outside, stalled, wall_force = torch.stack((
                            outcome.progress[0], outcome.success[0], outcome.base_fall[0],
                            outcome.track_fall[0], outcome.outside[0], stuck[0], sim.wall_force[0],
                        )).tolist()
                        max_progress = max(max_progress, progress)
                        if np.isfinite(wall_force):
                            wall_force_sum += wall_force
                            wall_force_peak = max(wall_force_peak, wall_force)
                            wall_force_samples += 1
                        else:
                            result = "nonfinite"
                            break
                        if success or base_fall or track_fall or outside or stalled:
                            result = ("success" if success else "fall" if base_fall else
                                      "track_fall" if track_fall else "outside" if outside else "stuck")
                            break
                        if viewer:
                            now = time.monotonic()
                            if viewer.connected() and now >= next_frame:
                                terminal_state = s[0].cpu().numpy()
                                viewer.update(sim, status_text(episode, args, seed, elapsed,
                                                               progress, max_progress, corridor,
                                                               terminal_state, rows))
                                next_frame = now+1/args.fps
                            deadline = max(deadline+DT, time.monotonic())
                            time.sleep(max(0.0, deadline-time.monotonic()))
                if result != "nonfinite":
                    terminal_state = s[0].cpu().numpy()
                row = {
                    "episode": episode+1, "seed": seed, "result": result,
                    "seconds": elapsed, "steps": step, "corridor_length_m": corridor.length,
                    "bends": len(corridor.headings)-1,
                    "wall_force_mean_n": wall_force_sum / max(1, wall_force_samples),
                    "wall_force_peak_n": wall_force_peak,
                    "final_progress_fraction": float(np.clip((progress-1.15)/total, 0, 1)),
                    "max_progress_fraction": float(np.clip((max_progress-1.15)/total, 0, 1)),
                }
                rows.append(row)
                save_report(output, args, rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if viewer:
                    message = status_text(episode, args, seed, elapsed, progress, max_progress,
                                          corridor, terminal_state, rows, result)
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
