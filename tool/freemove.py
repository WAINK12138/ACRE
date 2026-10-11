#!/usr/bin/env python3
"""
ACRE-ObjNav3D Free Move (OpenCV)

First-person agent navigation in habitat-sim scenes.
左键拖拽: 环顾四周 | WASD: 移动 | R/F: 升降 | Shift: 加速 | ESC: 退出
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


def bgra_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert RGBA → BGR (habitat-sim color_sensor outputs RGBA)."""
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    return frame


class FreeMoveViewer:
    """First-person free-move viewer using off-screen habitat-sim + OpenCV."""

    def __init__(self, settings: dict) -> None:
        # ── Simulator ────────────────────────────────────────────────
        cfg = make_cfg(settings)
        self.sim = habitat_sim.Simulator(cfg)
        self.agent_id = 0
        self.default_agent = self.sim.get_agent(self.agent_id)
        self.render_camera = self.default_agent.scene_node.node_sensor_suite.get(
            "color_sensor"
        )
        self.sensor_height = settings.get("sensor_height", 0.88)

        # ── Window dimensions ────────────────────────────────────────
        self.win_w = settings.get("width", 1280)
        self.win_h = settings.get("height", 960)

        # ── Agent state ──────────────────────────────────────────────
        self.pos = np.array([0.0, 0.0, 0.0])  # 身体位置（地面）
        self.yaw = 0.0    # 水平朝向（弧度），绕 Y 轴
        self.pitch = 0.0  # 垂直俯仰（弧度），绕本地 X 轴
        self._pick_start_position()

        # ── Input state ──────────────────────────────────────────────
        self.keys_held: Set[int] = set()
        self._last_mouse: Optional[tuple[int, int]] = None
        self._mouse_down = False
        self.run = True

        self._apply_state()

    # ──────────────────────────────────────────────────────────────────
    # Initial position
    # ──────────────────────────────────────────────────────────────────

    def _pick_start_position(self) -> None:
        """选择一个可导航的随机点作为起始位置."""
        pf = self.sim.pathfinder
        if pf is not None and pf.is_loaded:
            pt = pf.get_random_navigable_point()
            self.pos = np.array([pt[0], pt[1], pt[2]])
            print(f"起始位置: ({self.pos[0]:.2f}, {self.pos[1]:.2f}, {self.pos[2]:.2f})")
        else:
            self.pos = np.array([0.0, 0.0, 0.0])
            print("警告: 导航网格未加载, 使用 (0,0,0) 作为起始位置")

    # ──────────────────────────────────────────────────────────────────
    # Apply state to simulator scene graph
    # ──────────────────────────────────────────────────────────────────

    def _apply_state(self) -> None:
        """将 self.pos / self.yaw / self.pitch 同步到 habitat-sim 场景图."""
        # Agent body: 位置为地面, 旋转只有 yaw
        body_rot = mn.Quaternion.rotation(
            mn.Rad(self.yaw), mn.Vector3(0, 1, 0)
        )
        self.default_agent.scene_node.translation = mn.Vector3(
            self.pos[0], self.pos[1], self.pos[2]
        )
        self.default_agent.scene_node.rotation = body_rot

        # Sensor（相机子节点）: 本地偏移(sensor_height) + 俯仰旋转
        self.render_camera.node.translation = mn.Vector3(0, self.sensor_height, 0)
        pitch_rot = mn.Quaternion.rotation(
            mn.Rad(self.pitch), mn.Vector3(1, 0, 0)
        )
        self.render_camera.node.rotation = pitch_rot

    # ──────────────────────────────────────────────────────────────────
    # Movement helpers
    # ──────────────────────────────────────────────────────────────────

    def _move_forward(self, speed: float) -> None:
        dx = -math.sin(self.yaw) * speed
        dz = -math.cos(self.yaw) * speed
        self._try_move(dx, dz)

    def _move_backward(self, speed: float) -> None:
        dx = math.sin(self.yaw) * speed
        dz = math.cos(self.yaw) * speed
        self._try_move(dx, dz)

    def _move_left(self, speed: float) -> None:
        dx = -math.cos(self.yaw) * speed
        dz = math.sin(self.yaw) * speed
        self._try_move(dx, dz)

    def _move_right(self, speed: float) -> None:
        dx = math.cos(self.yaw) * speed
        dz = -math.sin(self.yaw) * speed
        self._try_move(dx, dz)

    def _try_move(self, dx: float, dz: float) -> None:
        new_pos = self.pos.copy()
        new_pos[0] += dx
        new_pos[2] += dz

        pf = self.sim.pathfinder
        if pf is not None and pf.is_loaded:
            snapped = pf.snap_point(new_pos.tolist())
            if not math.isinf(snapped[1]):
                self.pos = np.array(snapped)
        else:
            self.pos = new_pos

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

        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_down = True
            self._last_mouse = cur
            return

        if event == cv2.EVENT_LBUTTONUP:
            self._mouse_down = False
            self._last_mouse = None
            return

        if event == cv2.EVENT_MOUSEMOVE and self._mouse_down and self._last_mouse is not None:
            dx = cur[0] - self._last_mouse[0]
            dy = cur[1] - self._last_mouse[1]
            sensitivity = 0.003
            self.yaw += dx * sensitivity
            self.pitch += dy * sensitivity
            self.pitch = max(-math.pi * 0.49, min(math.pi * 0.49, self.pitch))
            self._apply_state()
            self._last_mouse = cur

    # ──────────────────────────────────────────────────────────────────
    # Keyboard handling
    # ──────────────────────────────────────────────────────────────────

    def _handle_key(self, key: int) -> None:
        # ESC → exit
        if key == 27:
            self.run = False
            return

        # H → help
        if key == ord("h") or key == ord("H"):
            print(self._help_text())
            return

        # R/F → 升降
        if key == ord("r") or key == ord("R"):
            self.pos[1] += 0.25
            self._apply_state()
            return
        if key == ord("f") or key == ord("F"):
            self.pos[1] -= 0.25
            self._apply_state()
            return

        # Q/E → 转向（微调视角）
        if key == ord("q") or key == ord("Q"):
            self.yaw += math.radians(15)
            self._apply_state()
            return
        if key == ord("e") or key == ord("E"):
            self.yaw -= math.radians(15)
            self._apply_state()
            return

        # WASD → 移动
        moved = True
        if key == ord("w") or key == ord("W"):
            self._move_forward(0.25)
        elif key == ord("s") or key == ord("S"):
            self._move_backward(0.25)
        elif key == ord("a") or key == ord("A"):
            self._move_left(0.25)
        elif key == ord("d") or key == ord("D"):
            self._move_right(0.25)
        else:
            moved = False

        if moved:
            self._apply_state()

    # ──────────────────────────────────────────────────────────────────
    # Help text
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _help_text() -> str:
        return (
            "\n=================================\n"
            "ACRE-ObjNav3D 自由移动\n"
            "=================================\n"
            "鼠标:\n"
            "  左键拖拽    环顾四周\n\n"
            "键盘:\n"
            "  W/S         前进/后退\n"
            "  A/D         左移/右移\n"
            "  Q/E         左转/右转 15°\n"
            "  R/F         上升/下降\n"
            "  H           显示帮助\n"
            "  ESC         退出\n"
            "================================="
        )

    # ──────────────────────────────────────────────────────────────────
    # Main loop
    # ──────────────────────────────────────────────────────────────────

    def run_loop(self) -> None:
        scene_id = self.sim.config.sim_cfg.scene_id
        win_title = f"ACRE-ObjNav3D FreeMove - {scene_id}"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_title, self.win_w, self.win_h)
        cv2.setMouseCallback(win_title, self._on_mouse)

        print(self._help_text())
        print(f"场景 ID: {scene_id}")
        print(f"位置: ({self.pos[0]:.2f}, {self.pos[1]:.2f}, {self.pos[2]:.2f})")
        print()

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
        description="ACRE-ObjNav3D Free Move — 第一人称自由漫游"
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
    parser.add_argument("--width", type=int, default=1280, help="Window width")
    parser.add_argument("--height", type=int, default=720, help="Window height")
    parser.add_argument("--hfov", type=float, default=90, help="Horizontal FOV")
    parser.add_argument(
        "--sensor-height", type=float, default=0.88, help="Camera sensor height"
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

        print(f"\n场景 ID: {scene}")
        print(f"数据集配置: {dataset_path}")
        print()

    # ── 命令行模式：--scene 已指定，确保 dataset 有默认值 ──────────
    if dataset_path is None:
        dataset_path = (
            "/home/imf/cgy/habitat/habitat-lab/data/versioned_data"
            "/hm3d-0.2/hm3d/minival/hm3d_minival_basis.scene_dataset_config.json"
        )

    settings = _make_freemove_settings(
        scene=scene,
        dataset=dataset_path,
        width=args.width,
        height=args.height,
        hfov=args.hfov,
        sensor_height=args.sensor_height,
    )

    viewer = FreeMoveViewer(settings)
    viewer.run_loop()


def _make_freemove_settings(
    scene: str,
    dataset: str = "default",
    width: int = 1280,
    height: int = 720,
    hfov: float = 90,
    sensor_height: float = 0.88,
    zfar: float = 1000.0,
) -> dict:
    """构建设置字典供 FreeMoveViewer 使用."""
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
        "default_agent_navmesh": True,  # 自动加载导航网格
        "navmesh_include_static_objects": False,
    }


if __name__ == "__main__":
    main()
