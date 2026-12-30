"""Reusable Viser renderer for physical collision geometry and corridor maps."""
import threading
import numpy as np
from .model import BODIES, source_geometry
from .scan_view import ScanCloud


def translate_camera(camera, delta):
    """Move the orbit center and camera together without resetting the view."""
    position = np.asarray(camera.position, dtype=float).copy()
    look_at = np.asarray(camera.look_at, dtype=float).copy()
    camera.position = position + delta
    camera.look_at = look_at + delta



def add_goal_marker(scene, xy, radius=0.5):
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    vertices = np.vstack(([0, 0, 0], np.column_stack((radius * np.cos(theta),
                        radius * np.sin(theta), np.zeros_like(theta)))))
    faces = np.array([[0, i + 1, (i + 1) % 64 + 1] for i in range(64)], dtype=np.int32)
    return scene.add_mesh_simple("/goal", vertices=vertices, faces=faces,
                                 position=(*xy, 0.008), color=(50, 150, 255))


class ValidationViewer:
    def __init__(self, host, port, hide_scan=False, scan_point_size=0.025):
        import viser
        import trimesh
        self.server = viser.ViserServer(host=host, port=port)
        self.server.scene.set_up_direction("+z")
        self.map_handles = []
        self.corridor = None
        self._robot_position = None
        self.scan = ScanCloud(self.server, hidden=hide_scan, point_size=scan_point_size)
        self.terrain = None
        self.geometry = None
        self.pause = self.server.gui.add_checkbox("暂停验证", initial_value=False)
        self.follow = self.server.gui.add_checkbox("跟随机器人", initial_value=False)
        reset_view = self.server.gui.add_button("定位机器人 / 重置视角")
        self.skip = threading.Event()
        next_map = self.server.gui.add_button("跳过当前地图")
        self.info = self.server.gui.add_markdown("等待加载地图")

        @next_map.on_click
        def _(_event):
            self.skip.set()

        @reset_view.on_click
        def _reset_view(event):
            if event.client is not None and self.corridor is not None:
                self.place_camera(event.client)

        @self.server.on_client_connect
        def _camera(client):
            if self.corridor is not None:
                self.place_camera(client)

        self.frames = {
            name: self.server.scene.add_frame("/robot/" + name, show_axes=False)
            for name in BODIES
        }
        for body, g in source_geometry():
            pos = tuple(map(float, g.get("pos", "0 0 0").split()))
            quat = tuple(map(float, g.get("quat", "1 0 0 0").split()))
            size = tuple(map(float, g.get("size", "0.03").split()))
            color = (245, 136, 30) if g.get("class") == "track_pad" else (67, 155, 96)
            name = f"/robot/{body}/{g.get('name')}"
            if g.get("fromto"):
                ends = np.asarray([float(v) for v in g.get("fromto").split()]).reshape(2, 3)
                direction = ends[1] - ends[0]
                mesh = trimesh.creation.capsule(radius=size[0], height=np.linalg.norm(direction))
                transform = trimesh.geometry.align_vectors([0, 0, 1], direction)
                transform[:3, 3] = ends.mean(0)
                mesh.apply_transform(transform)
                self.server.scene.add_mesh_simple(
                    name, vertices=mesh.vertices, faces=mesh.faces, color=color
                )
            else:
                self.server.scene.add_box(
                    name, dimensions=tuple(2*v for v in size), position=pos,
                    wxyz=quat, color=color
                )

    def place_camera(self, client):
        p = self._robot_position
        if p is None:
            p = self.corridor.spawn
        client.camera.position = (p[0] + 1.5, p[1] - 7.0, 6.0)
        client.camera.look_at = (p[0] + 1.5, p[1], 0.25)

    def _track_position(self, position, clients):
        """Follow XY motion only; retain each client's orbit, pan and zoom."""
        position = np.array([position[0], position[1], 0.0], dtype=float)
        previous = self._robot_position
        self._robot_position = position
        if not self.follow.value or previous is None:
            return
        delta = position - previous
        if np.any(delta):
            for client in clients:
                translate_camera(client.camera, delta)

    def set_map(self, corridor, terrain, geometry):
        for handle in reversed(self.map_handles):
            handle.remove()
        self.map_handles.clear()
        first_map = self.corridor is None
        self.corridor = corridor
        self.terrain = terrain
        self.geometry = geometry
        self.scan.cloud.visible = False
        low, high = corridor.bounds
        center = (low + high)/2
        size = high-low+4
        self.map_handles.append(self.server.scene.add_grid(
            "/ground", width=float(size[0]), height=float(size[1]),
            position=(*center, 0.0)
        ))
        for box in corridor.boxes:
            q = (np.cos(box.yaw/2), 0, 0, np.sin(box.yaw/2))
            self.map_handles.append(self.server.scene.add_box(
                "/terrain/" + box.name,
                dimensions=(2*box.half[0], 2*box.half[1], box.height),
                position=(*box.xy, box.height/2), wxyz=q,
                color=(100, 112, 125) if box.name.startswith("wall") else (205, 126, 45)
            ))
        for name, xy, color in (
            ("start", corridor.spawn, (60, 200, 100)),
            ("goal", corridor.goal, (50, 150, 255))
        ):
            if corridor.is_open and name == "goal":
                self.map_handles.append(add_goal_marker(self.server.scene, xy))
                continue
            self.map_handles.append(self.server.scene.add_box(
                "/" + name, dimensions=(0.15, 0.75, 0.012),
                position=(*xy, 0.006), color=color
            ))
        clients = self.server.get_clients().values()
        self._track_position(corridor.spawn, clients)
        if first_map:
            for client in clients:
                self.place_camera(client)

    def connected(self):
        return bool(self.server.get_clients())

    def update(self, sim, text):
        clients = self.server.get_clients()
        if clients:
            poses = sim.body_poses()
            for name, pose in zip(BODIES, poses):
                self.frames[name].position = pose[:3]
                self.frames[name].wxyz = pose[[6, 3, 4, 5]]
            state = sim.state()
            self.scan.update(state, self.terrain, self.geometry)
            self._track_position(poses[0, :3], clients.values())
        self.info.content = text
