"""Presentation only: convert real TGI terrain samples into Viser point data."""
import numpy as np
from .scan_config import SCAN_COUNT, SCAN_FORWARD, SCAN_BACKWARD, SCAN_WIDTH, SCAN_SPACING

SCAN_Z_OFFSET = 0.02
GROUND_COLOR = (55, 215, 255)
OBSTACLE_COLOR = (255, 184, 35)
HIGH_COLOR = (255, 65, 85)


def point_cloud_arrays(xy, height):
    """Keep the queried XY and height; offset markers slightly for visibility."""
    xy = np.asarray(xy, dtype=np.float32)
    height = np.asarray(height, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2 or height.shape != (len(xy),):
        raise ValueError("Expected XY (N, 2) and height (N,)")
    points = np.column_stack((xy, height + SCAN_Z_OFFSET))
    colors = np.empty((len(xy), 3), dtype=np.uint8)
    colors[:] = GROUND_COLOR
    colors[height >= 0.025] = OBSTACLE_COLOR
    colors[height >= 0.25] = HIGH_COLOR
    return points, colors


class ScanCloud:
    """Shared Viser scan overlay, evaluated only when visible to a client."""
    def __init__(self, server, hidden=False, point_size=0.045):
        self.server = server
        self.enabled = server.gui.add_checkbox("显示 TGI 地形扫描", initial_value=not hidden)
        self.cloud = server.scene.add_point_cloud(
            "/tgi_scan", points=np.zeros((SCAN_COUNT, 3), dtype=np.float32),
            colors=np.zeros((SCAN_COUNT, 3), dtype=np.uint8),
            point_size=point_size
        )
        self.cloud.visible = False
        server.gui.add_markdown(
            f"**TGI 地形扫描：** {SCAN_COUNT} 点 · 前 {SCAN_FORWARD:g} m / 后 "
            f"{SCAN_BACKWARD:g} m / 宽 {SCAN_WIDTH:g} m · 间距 {SCAN_SPACING:g} m\n\n"
            "青色：地面 · 黄色：低障碍 · 红色：高障碍/墙"
        )

    def update(self, state, terrain, geometry):
        if not self.server.get_clients():
            return
        if not self.enabled.value:
            if self.cloud.visible:
                self.cloud.visible = False
            return
        import torch
        from .learning import terrain_scan
        with torch.no_grad():
            xy, height, _, _ = terrain_scan(state, terrain, geometry)
        points, colors = point_cloud_arrays(xy[0].cpu().numpy(), height[0].cpu().numpy())
        self.cloud.points = points
        self.cloud.colors = colors
        self.cloud.visible = True
