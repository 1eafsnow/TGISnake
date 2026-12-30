"""Remote browser: smooth random, fixed forward or trained actor; reward diagnostics."""
import argparse
import time
import numpy as np
import torch
from .terrain import (DEFAULT_OBSTACLES, DEFAULT_ARENA_SIZE, DEFAULT_GOAL_MIN_DISTANCE,
                      DEFAULT_GOAL_MAX_DISTANCE, add_terrain_arguments, terrain_from_args, episode_seed)
from .model import BODIES, source_geometry
from .sim import SnakeSim
from .timing import DT, DEFAULT_PHYSICS_HZ, physics_substeps
from .control import TRACK_SPEED_LIMIT, CONTROL_VERSION, Q_TARGET_LIMIT
from .floor_contact import SHELL_GROUPS
from .preview_actions import SmoothRandomAction, PreviewAlerts
from .reward_config import REWARD_VERSION, RewardConfig, advance_stall
from .scan_view import ScanCloud
from .web_viewer import add_goal_marker
from .scan_config import require_observation_version


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=42)
    add_terrain_arguments(p, default_mode=None, inherit=True)
    p.add_argument("--obstacles",type=int,default=None)
    p.add_argument("--fixed_map",action="store_true",help="Reuse the same map at every reset")
    p.add_argument("--speed",type=float,default=6.0,help="Nominal random forward belt speed, or fixed speed, rad/s")
    p.add_argument("--host",default="0.0.0.0")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--fps",type=float,default=15)
    p.add_argument("--physics_hz", type=int, default=DEFAULT_PHYSICS_HZ)
    p.add_argument("--hide_scan",action="store_true",help="Hide the TGI terrain scan at startup")
    p.add_argument("--scan_point_size",type=float,default=0.025,help="Scan marker diameter (m)")
    p.add_argument("--run_without_client",action="store_true",help="Do not pause physics when no browser is connected")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", help="Optional trained actor")
    mode.add_argument("--fixed_action", action="store_true", help="Use the original fixed forward test")
    p.add_argument("--random_period", type=float, default=2.5, help="Seconds between smooth random action keyframes")
    p.add_argument("--joint_range_deg", type=float, default=60.0, help="Maximum absolute random joint target, degrees")
    p.add_argument("--allow_reverse", action="store_true", help="Allow independent random belt reversal")
    p.add_argument("--episode_seconds",type=float,default=60)
    p.add_argument("--nconmax",type=int,default=256)
    p.add_argument("--njmax",type=int,default=1024)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True) if args.checkpoint else None
    train_cfg = checkpoint.get("args", {}) if checkpoint else {}
    for name, default in (("terrain_mode", "open"), ("obstacles", DEFAULT_OBSTACLES), ("arena_size", DEFAULT_ARENA_SIZE),
                          ("goal_min_distance", DEFAULT_GOAL_MIN_DISTANCE), ("goal_max_distance", DEFAULT_GOAL_MAX_DISTANCE)):
        if getattr(args, name) is None:
            setattr(args, name, train_cfg.get(name, default))
    if (not np.isfinite([args.speed, args.fps, args.scan_point_size, args.episode_seconds]).all()
            or not 0 <= args.speed <= TRACK_SPEED_LIMIT or args.fps <= 0 or args.scan_point_size <= 0
            or args.episode_seconds <= 0 or args.seed < 0 or args.obstacles < 0):
        p.error(f"speed must be 0–{TRACK_SPEED_LIMIT:g} rad/s and fps must be positive")
    if not (np.isfinite(args.random_period) and args.random_period >= 0.5 and 0 <= args.joint_range_deg <= 90):
        p.error("random_period must be at least 0.5 s and joint_range_deg must be between 0 and 90")
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    import viser
    from .learning import Actor, Terrain, Geometry, STATE, observe, reward
    round_index = 0
    corridor = terrain_from_args(args, args.seed if args.fixed_map else episode_seed(args.seed, round_index))
    sim = SnakeSim(corridor,1,args.device,args.nconmax,args.njmax, physics_hz=args.physics_hz)
    # Use the same terrain, geometry and reward as training.
    terrain = Terrain(corridor).to(args.device)
    geometry = Geometry().to(args.device)
    actor = None
    if args.checkpoint:
        actor = Actor().to(args.device).eval()
        if checkpoint.get("control_version") != CONTROL_VERSION:
            raise ValueError("Checkpoint controller differs; train with the updated controller first.")
        require_observation_version(checkpoint)
        actor.load_state_dict(checkpoint["actor"])
    server = viser.ViserServer(host=args.host,port=args.port)
    server.scene.set_up_direction("+z")
    map_handles = []
    def draw_map():
        for handle in reversed(map_handles):
            handle.remove()
        map_handles.clear()
        low, high = corridor.bounds
        center = (low+high)/2
        size = high-low+4
        map_handles.append(server.scene.add_grid(
            "/ground", width=float(size[0]), height=float(size[1]), position=(*center,0)
        ))
        for box in corridor.boxes:
            q = (np.cos(box.yaw/2),0,0,np.sin(box.yaw/2))
            map_handles.append(server.scene.add_box(
                "/terrain/"+box.name, dimensions=(2*box.half[0],2*box.half[1],box.height),
                position=(*box.xy,box.height/2),wxyz=q,
                color=(100,112,125) if box.name.startswith("wall") else (205,126,45)
            ))
        for name,xy,color in (("start",corridor.spawn,(60,200,100)),("goal",corridor.goal,(50,150,255))):
            if corridor.is_open and name == "goal":
                map_handles.append(add_goal_marker(server.scene, xy))
                continue
            map_handles.append(server.scene.add_box(
                "/"+name,dimensions=(0.15,0.75,0.012),position=(*xy,0.006),color=color
            ))
    draw_map()
    frames = {name:server.scene.add_frame("/robot/"+name,show_axes=False) for name in BODIES}
    shell_handles = {}
    for body,g in source_geometry():
        pos = tuple(map(float,g.get("pos","0 0 0").split()))
        quat = tuple(map(float,g.get("quat","1 0 0 0").split()))
        size = tuple(map(float,g.get("size","0.03").split()))
        color = (245,136,30) if g.get("class")=="track_pad" else (67,155,96)
        path = f"/robot/{body}/{g.get('name')}"
        if g.get("fromto"):
            import trimesh
            ends = np.asarray([float(v) for v in g.get("fromto").split()]).reshape(2, 3)
            direction = ends[1] - ends[0]
            mesh = trimesh.creation.capsule(radius=size[0], height=np.linalg.norm(direction))
            transform = trimesh.geometry.align_vectors([0, 0, 1], direction)
            transform[:3, 3] = ends.mean(0)
            mesh.apply_transform(transform)

            def add_geom(name, rgb):
                return server.scene.add_mesh_simple(name, vertices=mesh.vertices, faces=mesh.faces, color=rgb)
        else:
            def add_geom(name, rgb):
                return server.scene.add_box(name, dimensions=tuple(2 * v for v in size),
                                            position=pos, wxyz=quat, color=rgb)

        normal = add_geom(path, color)
        if g.get("name") in SHELL_GROUPS:
            red = add_geom(path + "_collision_alert", (240, 45, 55))
            orange = add_geom(path + "_floor_alert", (255, 165, 35))
            red.visible = False
            orange.visible = False
            shell_handles[g.get("name")] = (normal, red, orange)

    speed = server.gui.add_slider("履带名义速度 rad/s", min=0, max=TRACK_SPEED_LIMIT,
                                  step=0.1, initial_value=args.speed)
    if actor is None and not args.fixed_action:
        period = server.gui.add_slider("随机动作过渡时间 s", min=0.5, max=max(8., args.random_period),
                                       step=0.1, initial_value=args.random_period)
        joint_range = server.gui.add_slider("随机关节角度范围 ±°", min=0, max=90,
                                            step=1, initial_value=args.joint_range_deg)
        reverse = server.gui.add_checkbox("允许履带反向随机", initial_value=args.allow_reverse)
    pause = server.gui.add_checkbox("暂停",initial_value=False)
    scan = ScanCloud(server, hidden=args.hide_scan, point_size=args.scan_point_size)
    reset_btn = server.gui.add_button("重置 / 下一张地图")
    reset_requested = False
    @reset_btn.on_click
    def _(_event):
        nonlocal reset_requested
        reset_requested = True
    info = server.gui.add_markdown("等待运行")
    diagnostics = server.gui.add_markdown("等待惩罚诊断")
    mode_name = "checkpoint 策略" if actor is not None else "固定前进" if args.fixed_action else "平滑随机"
    saved_rewards = dict(checkpoint.get("reward_config", {})) if checkpoint else {}
    if checkpoint and checkpoint.get("reward_version") not in (REWARD_VERSION, "open_goal_ground_contact_posture_v6"):
        saved_rewards["stall_seconds"] = RewardConfig().stall_seconds
    config = RewardConfig(**saved_rewards)
    shells = list(shell_handles)
    shell_indices = torch.tensor([i for i, (_, g) in enumerate(source_geometry())
                                  if g.get("name") in shell_handles], device=args.device, dtype=torch.long)
    # Same order as source_geometry and the shell handles above.
    shell_groups = np.array([SHELL_GROUPS[name] for name in shells])
    random_action = SmoothRandomAction(args.seed)
    alerts = PreviewAlerts(3 + len(shells) + 4)
    # Ground groups, shell net forces, slip, effort, stall, outside.
    peaks = torch.zeros(3 + len(shells) + 4, device=args.device)
    # Weighted penalties: ground, nontrack, effort, slip, action, change, time, stall, outside, retreat.
    penalties = torch.zeros(13, device=args.device)
    last_reward = torch.zeros(1, device=args.device)
    motion = torch.zeros(3, device=args.device)
    state = sim.state()
    stall_ref, _ = terrain.project(state[:, :2])
    previous_progress = stall_ref.clone()
    stall_age = torch.zeros(1, device=args.device, dtype=torch.long)
    settle_age = torch.zeros_like(stall_age)
    previous_flags = None
    @server.on_client_connect
    def camera(client):
        client.camera.position = (corridor.spawn[0]+1.5,corridor.spawn[1]-7.0,6.0)
        client.camera.look_at = (corridor.spawn[0]+1.5,corridor.spawn[1],0.2)
    print(f"Remote viewer: http://<server-ip>:{args.port} ({mode_name})", flush=True)
    action = torch.zeros((1,6),device=args.device)
    next_frame = time.monotonic()
    deadline = next_frame
    t = 0.0
    while True:
        if reset_requested or t>=args.episode_seconds:
            if args.fixed_map:
                sim.reset()
            else:
                round_index += 1
                sim.close()
                del sim
                corridor = terrain_from_args(args, episode_seed(args.seed, round_index))
                sim = SnakeSim(corridor, 1, args.device, args.nconmax, args.njmax, physics_hz=args.physics_hz)
                terrain = Terrain(corridor).to(args.device)
                draw_map()
            t = 0.0
            state = sim.state()
            stall_ref, _ = terrain.project(state[:, :2])
            previous_progress = stall_ref.clone()
            stall_age.zero_()
            settle_age.zero_()
            motion.zero_()
            random_action.reset()
            action.zero_()
            peaks.zero_()
            penalties.zero_()
            last_reward.zero_()
            alerts.reset()
            previous_flags = None
            reset_requested = False
        if not pause.value and (args.run_without_client or server.get_clients()):
            with torch.no_grad():
                if actor is not None:
                    action = actor(observe(state, terrain, geometry, torch.full_like(state[:, 0], 1 - t / args.episode_seconds)))
                elif args.fixed_action:
                    action[:, [0, 5]] = speed.value / TRACK_SPEED_LIMIT
                else:
                    values = random_action.step(DT, period.value, speed.value, joint_range.value, reverse.value)
                    action.copy_(torch.as_tensor(values, device=args.device).reshape(1, 6))
                old_state = state
                state, force = sim.step(action)
                outcome = reward(old_state, state, action, terrain, geometry, force, config,
                                 ground_force=sim.ground_force, settle_age=settle_age)
                settle_age = outcome.settle_age
                stall_ref, stall_age, stuck = advance_stall(
                    torch, outcome.progress, stall_ref, stall_age, outcome.done | (settle_age > 0), config, DT
                )
                last_reward = outcome.value - config.stall_penalty * stuck.float()
                motion = torch.stack((DT * config.move_reward * outcome.move_score[0],
                                      DT * config.settle_reward * outcome.settle_score[0],
                                      settle_age[0].float() * DT))
                magnitude = torch.linalg.vector_norm(force[0, shell_indices], dim=-1)
                signals = torch.cat((sim.ground_force[0], magnitude,
                                     torch.stack((outcome.slip_cost[0], outcome.effort_cost[0],
                                                  stuck[0].float(), outcome.outside[0].float()))))
                # Capture any brief contact between two browser frames.
                peaks = torch.maximum(peaks, signals)
                costs = torch.stack((
                    config.ground_contact * outcome.ground_contact_cost[0],
                    config.nontrack_contact * outcome.collision_cost[0],
                    config.joint_effort * outcome.effort_cost[0],
                    config.belt_slip * outcome.slip_cost[0],
                    config.action * action.square().mean(),
                    config.smoothness * (action - old_state[:, 28:34]).square().mean(),
                    torch.full_like(outcome.value[0], config.time),
                    config.stall_penalty * stuck[0].float(),
                    config.failure * outcome.outside[0].float(),
                    config.progress * (previous_progress[0] - outcome.progress[0]).clamp_min(0),
                    config.pitch_change * outcome.pitch_change_cost[0],
                    config.pitch_neutral * outcome.pitch_neutral_cost[0],
                    config.base_height * outcome.base_height_cost[0],
                ))
                previous_progress = outcome.progress
                penalties = torch.maximum(penalties, costs)
            t += DT
        now = time.monotonic()
        if server.get_clients() and now>=next_frame:
            # Transfer diagnostics only at viewer FPS, not each simulation step.
            snapshot = torch.cat((state[0], peaks, penalties, motion, last_reward.reshape(1))).cpu().numpy()
            if not np.isfinite(snapshot).all():
                pause.value = True
                diagnostics.content = "🔴 **检测到非数值仿真状态，请重置地图。**"
                next_frame = now + 1 / args.fps
                time.sleep(DT)
                continue
            poses = sim.body_poses()
            for name, pose in zip(BODIES, poses):
                frames[name].position = pose[:3]
                frames[name].wxyz = pose[[6, 3, 4, 5]]
            scan.update(state, terrain, geometry)
            s = snapshot[:STATE]
            values = snapshot[STATE:STATE + len(alerts.until)]
            costs = snapshot[STATE + len(alerts.until):-4]
            move_bonus, settle_bonus, hold_seconds = snapshot[-4:-1]
            progress = corridor.project(s[:2])[0]
            targets = s[28:34]
            angles = np.rad2deg(targets[1:5] * Q_TARGET_LIMIT)
            info.content = (
                f"**动作模式：** {mode_name} · **仿真时间：** {t:.1f} s\n\n"
                f"**行进奖励：** {move_bonus:+.4f} · **静止奖励：** {settle_bonus:+.4f} · **静止确认：** {hold_seconds:.2f}/{config.settle_seconds:.2f} s\n\n"
                f"**地图种子：** {corridor.seed} · **目标距离：** {np.linalg.norm(s[:2]-corridor.goal):.2f} m\n\n"
                f"**任务进度：** {progress-corridor.progress_start:.2f} / {corridor.goal_station-corridor.progress_start:.2f} m\n\n"
                f"**履带目标 / 实际（rad/s）：** {targets[0]*TRACK_SPEED_LIMIT:.1f}, {targets[5]*TRACK_SPEED_LIMIT:.1f} / {s[26]:.1f}, {s[27]:.1f}\n\n"
                f"**四关节目标（°）：** " + ", ".join(f"{v:+.1f}" for v in angles)
            )
            flags = np.concatenate((values[:3] > config.ground_contact_threshold,
                                    values[3:3+len(shells)] > config.contact_force_deadband,
                                    values[-4:] > [0.10, 0.50, 0.5, 0.5]))
            active = alerts.update(flags, t)
            if previous_flags is None or not np.array_equal(active, previous_flags):
                for i, name in enumerate(shells):
                    normal, red, orange = shell_handles[name]
                    # Floor-affected group is shown orange; red marks exact net-force shell.
                    ground = bool(active[shell_groups[i]])
                    collision = bool(active[3+i])
                    normal.visible = not (ground or collision)
                    orange.visible = ground
                    red.visible = collision and not ground
                previous_flags = active.copy()
            messages = []
            if active[:3].any():
                names = ["机身/连杆组", "前履带", "后履带"]
                messages.append("🟠 **碰撞体触地：** " + "、".join(n for n, flag in zip(names, active[:3]) if flag))
            if active[3:3+len(shells)].any():
                messages.append("🔴 **非履带碰撞：** " + "、".join(n for n, flag in zip(shells, active[3:3+len(shells)]) if flag))
            for flag, label in zip(active[-4:], ["履带明显打滑", "关节力矩较高", "停滞（训练会结束）", "越界（训练会结束）"]):
                if flag:
                    messages.append("⚠️ **" + label + "**")
            labels = ["碰撞体触地", "非履带碰撞", "关节力矩", "履带打滑", "动作幅度", "动作变化", "时间", "停滞", "越界", "远离目标", "俯仰动作变化", "俯仰偏离中立", "基座重心过高"]
            diagnostics.content = (
                ("\n\n".join(messages) if messages else "🟢 未触发明显异常行为") +
                "\n\n**最新单步奖励：** " + f"{snapshot[-1]:+.4f}" +
                "\n\n**帧间峰值惩罚（已乘权重）：**\n\n" +
                "\n".join(f"- {label}: {-float(value):.4f}" for label, value in zip(labels, costs)) +
                "\n\n橙色：触地组 · 红色：非履带碰撞（提示保留 0.6 s）"
            )
            peaks.zero_()
            penalties.zero_()
            next_frame = now+1/args.fps
        deadline = max(deadline+DT,time.monotonic())
        time.sleep(max(0,deadline-time.monotonic()))


if __name__ == "__main__":
    main()
