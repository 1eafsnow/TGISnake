"""Remote browser: fixed forward command or trained actor; collision visualization."""
import argparse
import time
import numpy as np
import torch
from .terrain import add_terrain_arguments, terrain_from_args, episode_seed
from .model import BODIES, source_geometry
from .sim import SnakeSim
from .timing import DEFAULT_PHYSICS_HZ, physics_substeps
from .control import TRACK_SPEED_LIMIT, CONTROL_VERSION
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
    p.add_argument("--speed",type=float,default=6.0,help="Both positive belt targets, rad/s")
    p.add_argument("--host",default="0.0.0.0")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--fps",type=float,default=15)
    p.add_argument("--physics_hz", type=int, default=DEFAULT_PHYSICS_HZ)
    p.add_argument("--hide_scan",action="store_true",help="Hide the TGI terrain scan at startup")
    p.add_argument("--scan_point_size",type=float,default=0.025,help="Scan marker diameter (m)")
    p.add_argument("--run_without_client",action="store_true",help="Do not pause physics when no browser is connected")
    p.add_argument("--checkpoint",help="Optional trained actor; without it use fixed action")
    p.add_argument("--episode_seconds",type=float,default=60)
    p.add_argument("--nconmax",type=int,default=256)
    p.add_argument("--njmax",type=int,default=1024)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True) if args.checkpoint else None
    train_cfg = checkpoint.get("args", {}) if checkpoint else {}
    for name, default in (("terrain_mode", "open"), ("obstacles", 12), ("arena_size", 12.0),
                          ("goal_min_distance", 3.0), ("goal_max_distance", 5.0)):
        if getattr(args, name) is None:
            setattr(args, name, train_cfg.get(name, default))
    if not 0<=args.speed<=TRACK_SPEED_LIMIT or args.fps<=0 or args.scan_point_size<=0 or args.episode_seconds<=0 or args.seed<0 or args.obstacles<0:
        p.error(f"speed must be 0–{TRACK_SPEED_LIMIT:g} rad/s and fps must be positive")
    try:
        physics_substeps(args.physics_hz)
    except ValueError as error:
        p.error(str(error))
    import viser
    from .learning import Actor, Terrain, Geometry, observe
    round_index = 0
    corridor = terrain_from_args(args, args.seed if args.fixed_map else episode_seed(args.seed, round_index))
    sim = SnakeSim(corridor,1,args.device,args.nconmax,args.njmax, physics_hz=args.physics_hz)
    # The fixed-action test uses the exact same terrain/geometry as training.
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
    for body,g in source_geometry():
        pos = tuple(map(float,g.get("pos","0 0 0").split()))
        quat = tuple(map(float,g.get("quat","1 0 0 0").split()))
        size = tuple(map(float,g.get("size","0.03").split()))
        color = (245,136,30) if g.get("class")=="track_pad" else (67,155,96)
        if g.get("fromto"):
            import trimesh
            ends = np.asarray([float(v) for v in g.get("fromto").split()]).reshape(2,3)
            direction = ends[1]-ends[0]
            center = ends.mean(0)
            mesh = trimesh.creation.capsule(radius=size[0],height=np.linalg.norm(direction))
            transform = trimesh.geometry.align_vectors([0,0,1],direction)
            transform[:3,3] = center
            mesh.apply_transform(transform)
            server.scene.add_mesh_simple(f"/robot/{body}/{g.get('name')}",vertices=mesh.vertices,faces=mesh.faces,color=color)
        else:
            server.scene.add_box(f"/robot/{body}/{g.get('name')}",dimensions=tuple(2*v for v in size),
                                 position=pos,wxyz=quat,color=color)
    speed = server.gui.add_slider("履带目标速度 rad/s",min=0,max=TRACK_SPEED_LIMIT,step=0.1,initial_value=args.speed)
    pause = server.gui.add_checkbox("暂停",initial_value=False)
    scan = ScanCloud(server, hidden=args.hide_scan, point_size=args.scan_point_size)
    reset_btn = server.gui.add_button("重置 / 下一张地图")
    reset_requested = False
    @reset_btn.on_click
    def _(_event):
        nonlocal reset_requested
        reset_requested = True
    info = server.gui.add_markdown("等待运行")
    @server.on_client_connect
    def camera(client):
        client.camera.position = (corridor.spawn[0]+1.5,corridor.spawn[1]-7.0,6.0)
        client.camera.look_at = (corridor.spawn[0]+1.5,corridor.spawn[1],0.2)
    print(f"Remote viewer: http://<server-ip>:{args.port} (fixed action unless --checkpoint)",flush=True)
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
            reset_requested = False
        if not pause.value and (args.run_without_client or server.get_clients()):
            if actor is None:
                action[:,[0,5]] = speed.value/TRACK_SPEED_LIMIT
            else:
                with torch.no_grad():
                    action = actor(observe(sim.state(), terrain, geometry, torch.full((1,), 1 - t / args.episode_seconds, device=args.device)))
            state,_ = sim.step(action)
            t += 0.02
        now = time.monotonic()
        if server.get_clients() and now>=next_frame:
            poses = sim.body_poses()
            for name,pose in zip(BODIES,poses):
                frames[name].position = pose[:3]
                frames[name].wxyz = pose[[6,3,4,5]]
            current = sim.state()
            scan.update(current, terrain, geometry)
            s = current[0].cpu().numpy()
            progress = corridor.project(s[:2])[0]
            info.content = f"**地图种子：** {corridor.seed}\n\n**仿真时间：** {t:.1f} s\n\n**任务进度：** {progress-corridor.progress_start:.2f} / {corridor.goal_station-corridor.progress_start:.2f} m\n\n**目标距离：** {np.linalg.norm(s[:2]-corridor.goal):.2f} m\n\n**履带实际转速：** {s[26]:.2f}, {s[27]:.2f} rad/s"
            contact = sim.ground_force[0].cpu().numpy() > 0
            info.content += f"\n\n**碰撞体触地：** 机身/连杆 {bool(contact[0])} · 前履带 {bool(contact[1])} · 后履带 {bool(contact[2])}"
            next_frame = now+1/args.fps
        deadline = max(deadline+0.02,time.monotonic())
        time.sleep(max(0,deadline-time.monotonic()))


if __name__ == "__main__":
    main()
