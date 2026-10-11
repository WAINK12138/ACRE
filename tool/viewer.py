#!/usr/bin/env python3
"""
ACRE-ObjNav3D Interactive Scene Viewer (OpenCV)

Orbit-controlled 3D viewer for habitat-sim scenes.
Uses habitat-sim off-screen rendering + OpenCV display.

Left-drag: orbit | Ctrl+Left-drag: pan | Scroll: zoom
WASD: move pivot | Arrows: move pivot up/down | H: help | ESC: exit
"""

import argparse
import gzip
import json
import math
import os
import sys
from typing import Optional, Set

import cv2
import magnum as mn
import numpy as np
import yaml
import habitat_sim
from habitat_sim.utils.settings import make_cfg


# ── Mouse state globals (OpenCV callbacks need nonlocal) ──────────────
# 使用实例变量 self._active_button 跟踪按键状态，避免依赖 flags 参数
# （某些 Linux OpenCV 版本在 MOUSEMOVE 时不传递正确的 flags）


def bgra_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert RGBA → BGR (habitat-sim color_sensor outputs RGBA)."""
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    return frame


def vec3_cross(a: mn.Vector3, b: mn.Vector3) -> mn.Vector3:
    """Cross product of two 3D vectors (magnum lacks this API)."""
    return mn.Vector3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


class InteractiveSceneViewer:
    """Orbit-controlled interactive viewer using off-screen habitat-sim + OpenCV."""

    def __init__(self, settings: dict) -> None:
        # ── Simulator ────────────────────────────────────────────────
        cfg = make_cfg(settings)
        self.sim = habitat_sim.Simulator(cfg)
        self.agent_id = 0
        self.default_agent = self.sim.get_agent(self.agent_id)
        self.render_camera = self.default_agent.scene_node.node_sensor_suite.get(
            "color_sensor"
        )
        self.sensor_height = settings.get("sensor_height", 1.5)

        # ── Window dimensions ────────────────────────────────────────
        self.win_w = settings.get("width", 1280)
        self.win_h = settings.get("height", 720)

        # ── Orbit state ──────────────────────────────────────────────
        self.pivot = mn.Vector3(0, 0, 0)
        self.azimuth = 0.0
        self.elevation = math.radians(45)
        self.distance = 5.0

        # ── Input state ──────────────────────────────────────────────
        self.keys_held: Set[int] = set()
        self._active_button: Optional[str] = None  # "left" | "right" | None
        self._last_pos: Optional[tuple[int, int]] = None
        self._prev_pos_for_pan: Optional[tuple[int, int]] = None
        self.run = True

        # ── Auto-fit initial view ────────────────────────────────────
        self._auto_fit()
        self._update_camera()

    # ──────────────────────────────────────────────────────────────────
    # Camera / orbit helpers
    # ──────────────────────────────────────────────────────────────────

    def _auto_fit(self) -> None:
        """Compute pivot and distance from scene bounds."""
        try:
            ss = self.sim.semantic_scene
            if ss is not None:
                aabb = ss.aabb
                cx, cy, cz = aabb.center_x, aabb.center_y, aabb.center_z
                self.pivot = mn.Vector3(cx, cy, cz)
                max_dim = max(aabb.size_x, aabb.size_y, aabb.size_z)
                if max_dim > 0:
                    self.distance = max_dim * 1.5
                    return
        except Exception:
            pass

        try:
            pf = self.sim.pathfinder
            if pf.is_loaded:
                bounds = pf.get_bounds()
                lo = mn.Vector3(bounds[0][0], bounds[0][1], bounds[0][2])
                hi = mn.Vector3(bounds[1][0], bounds[1][1], bounds[1][2])
                self.pivot = (lo + hi) * 0.5
                size = hi - lo
                max_dim = max(size.x, size.y, size.z)
                if max_dim > 0:
                    self.distance = max_dim * 1.5
                    return
        except Exception:
            pass

    def _orbit_eye(self) -> mn.Vector3:
        x = self.distance * math.cos(self.elevation) * math.sin(self.azimuth)
        y = self.distance * math.sin(self.elevation)
        z = self.distance * math.cos(self.elevation) * math.cos(self.azimuth)
        return self.pivot + mn.Vector3(x, y, z)

    def _update_camera(self) -> None:
        eye = self._orbit_eye()
        target = self.pivot

        # Agent body at eye, identity rotation
        self.default_agent.scene_node.translation = eye
        self.default_agent.scene_node.rotation = mn.Quaternion()

        # 清零 sensor 本地偏移（覆盖 make_cfg 中 sensor_height 带来的偏移）
        self.render_camera.node.translation = mn.Vector3(0, 0, 0)

        # Sensor 旋转：从 eye 看向 target（pivot）
        up = mn.Vector3(0, 1, 0)
        view = mn.Matrix4.look_at(eye, target, up)
        self.render_camera.node.rotation = mn.Quaternion.from_matrix(
            view.inverted().rotation()
        )

    # ──────────────────────────────────────────────────────────────────
    # Rendering
    # ──────────────────────────────────────────────────────────────────

    def render_frame(self) -> np.ndarray:
        """Render current view → BGR numpy array."""
        obs = self.sim.get_sensor_observations()
        return bgra_to_bgr(obs["color_sensor"])

    # ──────────────────────────────────────────────────────────────────
    # OpenCV mouse callback
    # ──────────────────────────────────────────────────────────────────

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        cur = (x, y)

        # ── Mouse wheel ──────────────────────────────────────────────
        if event == cv2.EVENT_MOUSEWHEEL:
            scroll_val = flags >> 16
            factor = 1.05 if scroll_val < 0 else 1.0 / 1.05
            self.distance *= factor
            self.distance = max(0.1, min(1000.0, self.distance))
            self._update_camera()
            return

        # ── Button down ──────────────────────────────────────────────
        if event == cv2.EVENT_LBUTTONDOWN:
            if flags & cv2.EVENT_FLAG_CTRLKEY:
                # Ctrl+左键 → 平移（取代原来的右键）
                self._active_button = "ctrl_left"
                self._prev_pos_for_pan = cur
            else:
                self._active_button = "left"
                self._last_pos = cur
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            # 保留空壳，无操作
            return

        # ── Button up ────────────────────────────────────────────────
        if event == cv2.EVENT_LBUTTONUP:
            self._active_button = None
            self._last_pos = None
            self._prev_pos_for_pan = None
            return

        if event == cv2.EVENT_RBUTTONUP:
            return

        # ── Mouse move ───────────────────────────────────────────────
        if event == cv2.EVENT_MOUSEMOVE:
            if self._active_button == "left" and self._last_pos is not None:
                # ── Orbit ────────────────────────────────────────
                dx = cur[0] - self._last_pos[0]
                dy = cur[1] - self._last_pos[1]
                sensitivity = 0.005
                self.azimuth -= dx * sensitivity
                self.elevation += dy * sensitivity
                self.elevation = max(-math.pi * 0.49,
                                     min(math.pi * 0.49, self.elevation))
                self._update_camera()
                self._last_pos = cur

            elif self._active_button == "ctrl_left" and self._prev_pos_for_pan is not None:
                # ── Pan ──────────────────────────────────────────
                dx = cur[0] - self._prev_pos_for_pan[0]
                dy = cur[1] - self._prev_pos_for_pan[1]
                forward = (self.pivot - self._orbit_eye()).normalized()
                r = vec3_cross(forward, mn.Vector3(0, 1, 0)).normalized()
                u = vec3_cross(r, forward).normalized()
                pan_speed = self.distance * 0.002
                self.pivot += r * (-dx * pan_speed) + u * (dy * pan_speed)
                self._update_camera()
                self._prev_pos_for_pan = cur

    # ──────────────────────────────────────────────────────────────────
    # Keyboard handling
    # ──────────────────────────────────────────────────────────────────

    def _handle_key(self, key: int) -> None:
        move_speed = self.distance * 0.05

        # ESC → exit
        if key == 27:
            self.run = False
            return

        # H → help
        if key == ord("h") or key == ord("H"):
            print(self._help_text())
            return

        # WASD / arrows
        forward_2d = (self.pivot - self._orbit_eye()).normalized()
        forward_2d.y = 0.0
        if forward_2d.length() > 0.001:
            forward_2d = forward_2d.normalized()
        right = vec3_cross(forward_2d, mn.Vector3(0, 1, 0)).normalized()

        moved = True
        if key == ord("w") or key == ord("W"):
            self.pivot += forward_2d * move_speed
        elif key == ord("s") or key == ord("S"):
            self.pivot -= forward_2d * move_speed
        elif key == ord("a") or key == ord("A"):
            self.pivot -= right * move_speed
        elif key == ord("d") or key == ord("D"):
            self.pivot += right * move_speed
        elif key == 82:  # UP arrow
            self.pivot.y += move_speed
        elif key == 84:  # DOWN arrow
            self.pivot.y -= move_speed
        else:
            moved = False

        if moved:
            self._update_camera()

    # ──────────────────────────────────────────────────────────────────
    # Help text
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _help_text() -> str:
        return (
            "\n=================================\n"
            "ACRE-ObjNav3D 场景查看器\n"
            "=================================\n"
            "鼠标:\n"
            "  左键拖动      环绕旋转\n"
            "  Ctrl+左键拖动 平移视野\n"
            "  滚轮          缩放\n\n"
            "键盘:\n"
            "  W/S         前后移动焦点\n"
            "  A/D         左右移动焦点\n"
            "  上/下        升降焦点\n"
            "  H           显示帮助\n"
            "  ESC         退出\n"
            "================================="
        )

    # ──────────────────────────────────────────────────────────────────
    # Main loop
    # ──────────────────────────────────────────────────────────────────

    def run_loop(self) -> None:
        scene_id = self.sim.config.sim_cfg.scene_id
        win_title = f"ACRE-ObjNav3D Scene Viewer - {scene_id}"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_title, self.win_w, self.win_h)
        cv2.setMouseCallback(win_title, self._on_mouse)

        print(self._help_text())
        dataset_path = self.sim.config.sim_cfg.scene_dataset_config_file
        print(f"当前场景 ID: {scene_id}")
        print(f"数据集配置: {dataset_path}")
        print(f"Pivot: ({self.pivot.x:.1f}, {self.pivot.y:.1f}, {self.pivot.z:.1f}), "
              f"Distance: {self.distance:.1f}m")

        while self.run:
            frame = self.render_frame()
            cv2.imshow(win_title, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            self._handle_key(key)

        cv2.destroyAllWindows()
        self.sim.close(destroy=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ACRE-ObjNav3D Interactive Scene Viewer"
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Scene ID (e.g. TEEsavR23oF)，覆盖配置文件",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Scene dataset config file path",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default=None,
        help="场景配置文件路径（默认 tool/scene.yaml）",
    )
    parser.add_argument("--width", type=int, default=2560, help="Window width")
    parser.add_argument("--height", type=int, default=1080, help="Window height")
    parser.add_argument("--hfov", type=float, default=90, help="Horizontal FOV")
    parser.add_argument(
        "--sensor-height", type=float, default=1.5, help="Camera sensor height"
    )

    args = parser.parse_args()

    scene = args.scene
    dataset_path = args.dataset

    # ── 如果没指定 --scene，从 scene.yaml 加载 ────────────────────
    if scene is None:
        cfg_path = args.cfg
        if cfg_path is None:
            cfg_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "scene.yaml"
            )

        if not os.path.exists(cfg_path):
            print(f"\n错误：未找到配置文件 {cfg_path}，且未指定 --scene\n")
            sys.exit(1)

        with open(cfg_path, "r") as f:
            sc = yaml.safe_load(f)

        if sc is None:
            print(f"\n错误：配置文件 {cfg_path} 为空\n")
            sys.exit(1)

        scene = sc.get("scene")
        scene_index = sc.get("scene_index")
        if not scene and scene_index is None:
            print(f"\n错误：配置文件中未找到 scene 或 scene_index 字段\n")
            sys.exit(1)

        content_dir = sc.get("content_dir")
        if not content_dir or not os.path.isdir(content_dir):
            print(f"\n错误：content_dir 不存在或未配置: {content_dir}\n")
            sys.exit(1)

        # ── 如果给的是数字索引，从 content_dir 中按排序查找 ────
        if not scene:
            scene_files = sorted(
                f for f in os.listdir(content_dir) if f.endswith(".json.gz")
            )
            if not scene_files:
                print(f"\n错误：content_dir 中没有 .json.gz 文件\n")
                sys.exit(1)
            scene_idx = int(scene_index) % len(scene_files)
            scene = scene_files[scene_idx].replace(".json.gz", "")
            print(f"[scene.yaml] scene_index: {scene_index} → scene: {scene}  ({scene_idx}/{len(scene_files)-1})")

        # ── 读取对应场景的 content JSON 文件 ────────────────────
        content_path = os.path.join(content_dir, f"{scene}.json.gz")
        if not os.path.exists(content_path):
            print(f"\n错误：找不到场景文件 {content_path}\n")
            sys.exit(1)

        with gzip.open(content_path, "rt") as f:
            content = json.load(f)

        episodes = content.get("episodes", [])
        if not episodes:
            print(f"\n错误：场景文件 {content_path} 中没有 episodes\n")
            sys.exit(1)

        # 只用第一个 episode 获取 scene_dataset_config（预览场景不需要 episode 信息）
        ep = episodes[0]
        rel_cfg = ep.get("scene_dataset_config", "")
        if rel_cfg.startswith("./"):
            rel_cfg = rel_cfg[2:]
        idx = content_dir.find("/data/datasets/")
        if idx >= 0:
            habitat_root = content_dir[:idx]
            dataset_path = os.path.join(habitat_root, rel_cfg)
        else:
            dataset_path = rel_cfg

        print(f"\n[scene.yaml] 场景 ID: {scene}")
        print(f"[scene.yaml] 数据集配置: {dataset_path}")
        print()

    # ── 命令行模式：--scene 已指定，确保 dataset 有默认值 ──────────
    if dataset_path is None:
        dataset_path = (
            "/home/imf/cgy/habitat/habitat-lab/data/versioned_data"
            "/hm3d-0.2/hm3d/minival/hm3d_minival_basis.scene_dataset_config.json"
        )

    settings = _make_viewer_settings(
        scene=scene,
        dataset=dataset_path,
        width=args.width,
        height=args.height,
        hfov=args.hfov,
        sensor_height=args.sensor_height,
    )

    viewer = InteractiveSceneViewer(settings)
    viewer.run_loop()


def _make_viewer_settings(
    scene: str,
    dataset: str = "default",
    width: int = 1280,
    height: int = 720,
    hfov: float = 90,
    sensor_height: float = 1.5,
    zfar: float = 1000.0,
) -> dict:
    """Build a complete settings dict for InteractiveSceneViewer.

    Use this helper when launching the viewer programmatically from other
    scripts (e.g. overview.py, main.py).
    """
    import magnum as mn  # noqa: F811

    return {
        "scene_dataset_config_file": dataset,
        "scene": scene,
        "width": width,
        "height": height,
        "hfov": hfov,
        "zfar": zfar,
        "clear_color": mn.Color4.from_linear_rgb_int(0),
        "color_sensor": True,
        "depth_sensor": False,
        "semantic_sensor": False,
        "ortho_rgba_sensor": False,
        "ortho_depth_sensor": False,
        "ortho_semantic_sensor": False,
        "fisheye_rgba_sensor": False,
        "fisheye_depth_sensor": False,
        "fisheye_semantic_sensor": False,
        "equirect_rgba_sensor": False,
        "equirect_depth_sensor": False,
        "equirect_semantic_sensor": False,
        "sensor_height": sensor_height,
        "agent_radius": 0.1,
        "seed": 1,
        "enable_physics": False,
        "enable_hbao": False,
        "default_agent_navmesh": False,
        "navmesh_include_static_objects": False,
    }


if __name__ == "__main__":
    main()
