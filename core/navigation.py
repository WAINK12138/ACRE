"""局部导航模块 — 与 L3MVN sem_exp.py 的 _plan + _get_stg 完全一致。

核心机制:
1. FMMPlanner 含 around 避墙惩罚场
2. visited_vis 连续轨迹线标记已走过区域为可通行
3. 碰撞时扇形区域标记 + col_width 递增
4. replan 检测 → 连续 replan 超限触发 clear_flag
5. 俯仰角控制 (eve_angle): 前方未探索时低头扫描
"""

import math
import cv2
import numpy as np
import skimage.morphology

from utils.fmm_planner import FMMPlanner
import utils.pose as pu

# 动作 ID 映射 (与 L3MVN 完全一致)
ACTION_ID_TO_NAME = {
    0: "stop",
    1: "move_forward",
    2: "turn_left",
    3: "turn_right",
    4: "look_up",
    5: "look_down",
}


def draw_line(start, end, mat, steps=25, w=1):
    """在 mat 上从 start 到 end 画一条宽为 2*w 的线段"""
    for i in range(steps + 1):
        x = int(np.rint(start[0] + (end[0] - start[0]) * i / steps))
        y = int(np.rint(start[1] + (end[1] - start[1]) * i / steps))
        mat[x - w:x + w, y - w:y + w] = 1
    return mat


class NavigationModule:
    def __init__(self, config):
        self.map_resolution = int(config['mapping']['resolution'] * 100)  # 5 cm/pixel
        self.turn_angle = 30.0  # Habitat 默认转角 (度)
        self.collision_threshold = 0.10  # 碰撞判定阈值 (米)
        self.safe_dist = config.get('navigation', {}).get('safe_dist', 0.13)  # 碰撞标记安全距离
        self.collision_point_dist = config.get('navigation', {}).get('collision_point_dist', 0.5)  # 碰撞点距离
        self.collision_rect_width = config.get('navigation', {}).get('collision_rect_width', 3)  # 碰撞标记矩形宽度（像素）

        self.selem = skimage.morphology.disk(3)  # 半径 4 × 0.05m = 0.20m，略大于机器人半径 0.18m
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        self.collision_map = None
        self.visited = None
        self.visited_vis = None
        self.col_width = 1
        self.collision_n = 0
        self.replan_count = 0
        self.curr_loc = None
        self.last_loc = None
        self.last_action = None
        self.eve_angle = 0  # 俯仰角状态 (L3MVN)
        self._eve_returning = False  # 是否正在从最大俯角回升
        self._eve_scan_cycles = 0  # 已完成完整低头→抬头轮数

    def reset(self):
        self.collision_map = None
        self.visited = None
        self.visited_vis = None
        self.col_width = 1
        self.collision_n = 0
        self.replan_count = 0
        self.curr_loc = None
        self.last_loc = None
        self.last_action = None
        self.eve_angle = 0
        self._eve_returning = False
        self._eve_scan_cycles = 0

    def plan(self, planner_inputs):
        """L3MVN 原版局部规划策略 (含俯仰角控制)。

        Args:
            planner_inputs: dict with keys:
                'map_pred':     (H, W) obstacle map (二值化后的)
                'exp_pred':     (H, W) explored map
                'goal':         (H, W) goal map (目标点设为 1)
                'pose_pred':    [start_x_m, start_y_m, start_o_deg] 智能体位姿 (米/度)
                'new_goal':     bool  是否刚选了新目标
                'found_goal':   bool  是否已发现最终目标物体

        Returns:
            dict with:
                'action':     str — action name
                'clear_flag': bool — True 表示需要清空地图重建
                'eve_angle':  float — 当前俯仰角 (度)
        """
        map_pred = np.rint(planner_inputs['map_pred'])
        exp_pred = np.rint(planner_inputs['exp_pred'])
        goal = planner_inputs['goal']
        start_x, start_y, start_o = planner_inputs['pose_pred']
        new_goal = planner_inputs.get('new_goal', False)
        found_goal = planner_inputs.get('found_goal', False)

        H, W = map_pred.shape

        # 延迟初始化
        if self.collision_map is None:
            self.collision_map = np.zeros((H, W))
        if self.visited is None:
            self.visited = np.zeros((H, W))
        if self.visited_vis is None:
            self.visited_vis = np.zeros((H, W))

        self.last_loc = self.curr_loc
        self.curr_loc = [start_x, start_y, start_o]

        # 计算 grid 坐标
        r = int(start_y * 100.0 / self.map_resolution)
        c = int(start_x * 100.0 / self.map_resolution)
        r = min(max(0, r), H - 1)
        c = min(max(0, c), W - 1)
        start = [r, c]

        # 标记已访问
        self.visited[start[0]:start[0] + 1, start[1]:start[1] + 1] = 1

        # 连续轨迹线 (draw_line from last_loc to curr_loc)
        if self.last_loc is not None:
            last_r = int(self.last_loc[1] * 100.0 / self.map_resolution)
            last_c = int(self.last_loc[0] * 100.0 / self.map_resolution)
            last_r = min(max(0, last_r), H - 1)
            last_c = min(max(0, last_c), W - 1)
            last_start = [last_r, last_c]
            self.visited_vis = draw_line(last_start, start, self.visited_vis)

        # --- 碰撞检测 (L3MVN 扇形标记) ---
        if self.last_action == 1 and not new_goal and self.last_loc is not None:
            x1, y1, t1 = self.last_loc
            x2, y2, _ = self.curr_loc
            buf = 4
            length = 2

            if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 0.05:
                self.col_width += 2
                if self.col_width == 7:
                    length = 4
                    buf = 3
                self.col_width = min(self.col_width, 5)
            else:
                self.col_width = 1

            dist = pu.get_l2_distance(x1, x2, y1, y2)
            if dist < self.collision_threshold:
                self.collision_n += 1
                width = self.col_width
                
                # 计算碰撞点位置（智能体前方一定距离）
                collision_dist = self.collision_point_dist  # 碰撞点距智能体中心约0.5米
                collision_x = x1 + collision_dist * np.cos(np.deg2rad(t1))
                collision_y = y1 + collision_dist * np.sin(np.deg2rad(t1))
                
                # 碰撞时标记障碍物区域（小范围扇形，在智能体前方）
                for i in range(length):
                    for j in range(width):
                        wx = x1 + 0.05 * \
                            ((i + buf) * np.cos(np.deg2rad(t1))
                             + (j - width // 2) * np.sin(np.deg2rad(t1)))
                        wy = y1 + 0.05 * \
                            ((i + buf) * np.sin(np.deg2rad(t1))
                             - (j - width // 2) * np.cos(np.deg2rad(t1)))
                        cr = int(wy * 100 / self.map_resolution)
                        cc = int(wx * 100 / self.map_resolution)
                        cr = min(max(0, cr), H - 1)
                        cc = min(max(0, cc), W - 1)
                        self.collision_map[cr, cc] = 1
                        
                # 【新增】碰撞后直接在 map_pred 中标记确信障碍物（1.0）
                # 在智能体前方 0.3 米到碰撞点之间标记矩形区域
                safe_dist = self.safe_dist  # 安全距离：智能体前方不标记（留给机器人自身空间）
                
                # 将碰撞点和当前坐标都转换为栅格坐标
                collision_cr = int(collision_y * 100 / self.map_resolution)
                collision_cc = int(collision_x * 100 / self.map_resolution)
                current_cr = int(y1 * 100 / self.map_resolution)
                current_cc = int(x1 * 100 / self.map_resolution)
                
                # 计算从智能体到碰撞点的方向向量
                dx = collision_cc - current_cc
                dy = collision_cr - current_cr
                distance = max(1, np.sqrt(dx*dx + dy*dy))  # 欧氏距离
                
                # 归一化方向向量
                dir_x = dx / distance
                dir_y = dy / distance
                
                # 垂直于前进方向的向量（用于宽度方向）
                perp_x = -dir_y
                perp_y = dir_x
                
                # 计算矩形参数
                # 起点：智能体前方 safe_dist 米处
                start_offset_pixels = int(safe_dist * 100 / self.map_resolution)  # 6 像素
                start_cr = int(current_cr + start_offset_pixels * dir_y)
                start_cc = int(current_cc + start_offset_pixels * dir_x)
                
                # 长度：从 safe_dist 到碰撞点的距离（确保为整数）
                rect_length = max(1, int(distance - start_offset_pixels))
                rect_width = self.collision_rect_width    # 矩形宽度（像素）
                
                # 遍历矩形区域内的所有像素
                for along in range(rect_length):  # 沿长度方向
                    for across in range(-rect_width//2, rect_width//2 + 1):  # 沿宽度方向
                        # 计算矩形内点的坐标（从 start_offset_pixels 处开始）
                        nr = int(start_cr + along * dir_y + across * perp_y)
                        nc = int(start_cc + along * dir_x + across * perp_x)
                        
                        if 0 <= nr < H and 0 <= nc < W:
                            map_pred[nr, nc] = 1.0  # 强制设为确信障碍物（用于地图融合）
                            self.collision_map[nr, nc] = 1  # 同时标记到持久碰撞地图（用于路径规划）
                            
                print(f"[Navigation] 碰撞检测：标记矩形区域 {rect_length}x{rect_width} 像素，从 ({start_cr},{start_cc}) 到 ({collision_cr},{collision_cc})")

        # --- 获取短期目标 ---
        stg, replan, stop = self._get_stg(map_pred, start, np.copy(goal))

        if replan:
            self.replan_count += 1
        else:
            self.replan_count = 0

        # --- clear_flag / replan_timeout ---
        # 碰撞超限 → clear_map 重建；replan 超限 → 直接停止
        if self.collision_n > 20:
            self.collision_n = 0
            self.replan_count = 0
            self.last_action = 0
            return {
                'action': 'stop',
                'clear_flag': True,
                'replan_timeout': False,
                'eve_angle': self.eve_angle,
            }
        if self.replan_count > 26:
            self.collision_n = 0
            self.replan_count = 0
            self.last_action = 0
            return {
                'action': 'stop',
                'clear_flag': False,
                'replan_timeout': True,
                'eve_angle': self.eve_angle,
            }
        clear_flag = False
        if new_goal:
            clear_flag = False  # L3MVN: self.info['clear_flag'] = 0 on new_goal

        # --- 确定性局部策略 (与 L3MVN 完全一致) ---
        # 只有找到了最终目标物体且 stop_flag=True 时才停止
        # clear_flag 触发时直接停止（由 main.py 接管）
        if stop and found_goal:
            action = 0  # Stop
        else:
            (stg_x, stg_y) = stg
            angle_st_goal = math.degrees(math.atan2(stg_x - start[0],
                                                    stg_y - start[1]))
            angle_agent = start_o % 360.0
            if angle_agent > 180:
                angle_agent -= 360

            relative_angle = (angle_agent - angle_st_goal) % 360.0
            if relative_angle > 180:
                relative_angle -= 360

            # --- 俯仰角控制 (修改：对准优先于低头，低头→抬头不穿插其他动作) ---
            # 检查 STG 方向前方 5 格处是否已探索
            eve_start_x = int(5 * math.sin(math.radians(angle_st_goal)) + start[0])
            eve_start_y = int(5 * math.cos(math.radians(angle_st_goal)) + start[1])
            eve_start_x = min(max(0, eve_start_x), H - 1)
            eve_start_y = min(max(0, eve_start_y), W - 1)

            if self.eve_angle < 0:
                # 低头/抬头序列进行中
                if exp_pred[eve_start_x, eve_start_y] == 0 and self.eve_angle > -60 and not self._eve_returning:
                    action = 5  # 继续低头（未到最大俯角且不在回升阶段）
                    self.eve_angle -= 30
                else:
                    self._eve_returning = True  # 已到最大俯角或已开始回升 → 不断抬头直到0
                    action = 4
                    self.eve_angle += 30
                    if self.eve_angle >= 0:
                        self.eve_angle = 0
                        self._eve_returning = False
                        self._eve_scan_cycles += 1  # 完成一轮完整扫描
            elif relative_angle > self.turn_angle / 2.:
                action = 3  # Right — 先对准
            elif relative_angle < -self.turn_angle / 2.:
                action = 2  # Left — 先对准
            elif exp_pred[eve_start_x, eve_start_y] == 0 and self._eve_scan_cycles == 0:
                action = 5  # look_down — 对准后低头，开始新周期
                self._eve_returning = False
                self.eve_angle -= 30
            else:
                action = 1  # Forward — 已扫描一轮仍未看清，直接前进
                self._eve_scan_cycles = 0

        self.last_action = action

        return {
            'action': ACTION_ID_TO_NAME.get(action, "stop"),
            'clear_flag': clear_flag,
            'replan_timeout': False,
            'eve_angle': self.eve_angle,
        }

    def _get_stg(self, grid, start, goal):
        """获取短期目标 (Short-Term Goal)，与 L3MVN sem_exp._get_stg 完全一致"""

        x1, y1 = 0, 0
        x2, y2 = grid.shape

        def add_boundary(mat, value=1):
            h, w = mat.shape
            new_mat = np.zeros((h + 2, w + 2)) + value
            new_mat[1:h + 1, 1:w + 1] = mat
            return new_mat

        # 膨胀障碍物
        traversible = skimage.morphology.binary_dilation(
            grid[x1:x2, y1:y2],
            self.selem) != True

        # 已走过的轨迹强制可通行 (L3MVN 核心：visited_vis 膨胀后覆盖普通障碍物)
        traversible[cv2.dilate(
            self.visited_vis[x1:x2, y1:y2],
            self.kernel) == 1] = 1

        # 【重要】碰撞地图最后应用，且不被 visited_vis 覆盖
        # 确保碰撞障碍物始终阻挡路径规划
        traversible[self.collision_map[x1:x2, y1:y2] == 1] = 0

        # 清除 agent 脚下区域
        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                    int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        traversible = add_boundary(traversible)
        goal = add_boundary(goal, value=0)

        planner = FMMPlanner(traversible)

        # 对 goal 膨胀 disk(10) 作为目标区域
        selem = skimage.morphology.disk(10)
        goal = skimage.morphology.binary_dilation(
            goal, selem) != True
        goal = 1 - goal * 1.
        planner.set_multi_goal(goal)

        state = [start[0] - x1 + 1, start[1] - y1 + 1]
        stg_x, stg_y, replan, stop = planner.get_short_term_goal(state)

        stg_x, stg_y = stg_x + x1 - 1, stg_y + y1 - 1

        return (stg_x, stg_y), replan, stop
