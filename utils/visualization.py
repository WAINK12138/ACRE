"""可视化工具：绘制检测框与语义地图。"""

import math

import cv2
import magnum as mn
import numpy as np

from utils.geometric import to_grid

# 语义通道颜色列表（顺序对应 channel 0, 1, 2, ...）
# 修改此列表即可自定义语义地图中各通道的颜色 (RGB)
SEMANTIC_CHANNEL_COLORS = [
    #     R    G    B
    (249, 127, 95), 
    (250, 162, 111),   
    (253, 205, 146), 
    (254, 225, 153),       
    (176, 214, 169),   
    (101, 189, 186), 
    (60, 155, 201),      
]

# 目标物体专属颜色（语义通道 idx=0，即 channel 3）
# 在 SEMANTIC_CHANNEL_COLORS 之外单独指定，不会被循环取色影响
TARGET_OBJECT_COLOR = (252, 117, 123)  # 纯蓝色（RGB），如有需要可自行修改

def draw_detections(image, detections):
    """
    功能：在图像上画出检测框、标签，并可选叠加 FastSAM 掩码     
    输入：image - RGB 图像 (H, W, 3)    
         detections - 检测结果列表，每个元素包含 'box' (xyxy), 'label', 'score', 'id', 可选 'mask' (H, W) 二值掩码       
    输出：带有检测框和标签的 RGB 图像
    """
    # 复制一份，防止修改原图
    vis_img = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det['box']
        label = f"{det['label']} {det['score']:.3f}"
        if det['id'] == 0:
            rgb = TARGET_OBJECT_COLOR  # 目标物体用专属颜色
        else:
            rgb = SEMANTIC_CHANNEL_COLORS[(det['id'] - 1) % len(SEMANTIC_CHANNEL_COLORS)]
        color = (rgb[2], rgb[1], rgb[0])  # RGB → BGR

        mask = det.get('mask')
        if mask is not None:
            mask = np.asarray(mask)
            if mask.ndim == 2 and mask.shape[:2] != vis_img.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.float32),
                    (vis_img.shape[1], vis_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = (mask > 0.5).astype(np.float32)
            if np.any(mask > 0):
                overlay = vis_img.astype(np.float32)
                mask_3c = mask[..., None]
                overlay_color = np.array(color, dtype=np.float32)
                overlay = overlay * (1.0 - mask_3c * 0.35) + overlay_color * (mask_3c * 0.35)
                vis_img = np.clip(overlay, 0, 255).astype(np.uint8)
        
        # 画框
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
        # 画标签背景
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
        cv2.rectangle(vis_img, (x1, y1 - h - 6), (x1 + w, y1), color, -1)
        # 写字
        cv2.putText(vis_img, label, (x1, y1 - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    return vis_img

def visualize_map(grid_map, agent_grid_pos=None, goal_grid_pos=None, collision_map=None,
                  agent_heading_deg=None):
    """
    将 KxMxM 的浮点数地图转换为可视化的彩色图片
    Channel 0: 障碍物 (灰色)
    Channel 1: 已探索 (白色)
    Channel 2: 墙壁 (浅蓝色)
    Channel 3+: 语义物体 (彩色，channel 3 为第一个语义通道即目标物体)
    
    参数：
        collision_map:      HxW 的 numpy 数组，值为 0 或 1，表示碰撞护栏区域
        agent_heading_deg:  机器人朝向角度（度），0° 朝右，90° 朝下，顺时针为正
                           提供时会在机器人位置画一个箭头指示朝向
    """
    C, H, W = grid_map.shape
    
    # 初始化背景为白色 (未知区域)
    vis_map = np.full((H, W, 3), 255.0, dtype=np.float32)
    
    # 计算各通道值
    explored = np.clip(grid_map[1], 0.0, 1.0)
    obstacle = np.clip(grid_map[0], 0.0, 1.0)
    wall = np.clip(grid_map[2], 0.0, 1.0) if C > 2 else np.zeros((H, W), dtype=np.float32)
    # 对墙壁做闭运算，可视化与 BFS 使用的 wall_closed 保持一致
    wall = cv2.morphologyEx((wall > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32)

    # ── 优先级：语义 > 墙壁 > 障碍物 > 已探索 ──
    # 语义"占据"阈值设较高（0.3），只有置信度足够高的区域才阻挡下层。
    # L3MVN 累积融合后，语义对象边缘有大片微量值（0.005~0.05），
    # 阈值太低会阻塞障碍物/已探索渲染，形成白色光晕环。
    # 障碍物/已探索用极低阈值即可，仅过滤纯浮点噪声。
    SEMANTIC_OCC_THRESH = 0.3
    MINOR_THRESH = 0.001
    semantic_occupied = np.zeros((H, W), dtype=bool)
    if C > 3:
        for i in range(3, C):
            semantic_occupied |= grid_map[i] > SEMANTIC_OCC_THRESH

    wall_binary = wall > 0.5  # 墙壁在闭运算后是二值化的
    wall_occupied = wall_binary & ~semantic_occupied
    obstacle_occupied = (obstacle > MINOR_THRESH) & ~semantic_occupied & ~wall_occupied
    explored_occupied = (explored > MINOR_THRESH) & ~semantic_occupied & ~wall_occupied & ~obstacle_occupied

    # 1. 绘制已探索区域（最低优先级，仅显示未被更高优先级占据的区域）
    if np.any(explored_occupied):
        explored_color = np.array([220, 220, 220], dtype=np.float32)
        alpha = (explored * explored_occupied)[..., None]
        vis_map = vis_map * (1.0 - alpha) + alpha * explored_color

    # 2. 绘制障碍物
    if np.any(obstacle_occupied):
        alpha = (obstacle * obstacle_occupied)[..., None]
        vis_map = vis_map * (1.0 - alpha) + alpha * np.array([171, 158, 146], dtype=np.float32)

    # 3. 绘制墙壁
    if np.any(wall_occupied):
        alpha = (wall * wall_occupied)[..., None]
        vis_map = vis_map * (1.0 - alpha) + alpha * np.array([189, 136, 161], dtype=np.float32)

    # 4. 绘制语义物体（最高优先级，各语义通道之间仍保持 alpha 混合）
    # channel 3+ 为语义通道，channel 3 (idx=0) 是目标物体，用专属颜色
    # channel 4+ (idx>=1) 从 SEMANTIC_CHANNEL_COLORS 循环取色
    for i in range(3, C):
        obj_val = np.clip(grid_map[i], 0.0, 1.0)
        if np.any(obj_val > 0):
            idx = i - 3
            if idx == 0:
                rgb = TARGET_OBJECT_COLOR
            else:
                rgb = SEMANTIC_CHANNEL_COLORS[(idx - 1) % len(SEMANTIC_CHANNEL_COLORS)]
            color = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)  # RGB→BGR
            alpha = obj_val[..., None]
            vis_map = vis_map * (1.0 - alpha) + alpha * color
    
    vis_map = np.clip(vis_map, 0, 255).astype(np.uint8)
            
    # 4. 绘制机器人位置 (红色圆圈 + 方向箭头)
    if agent_grid_pos is not None:
        r, c = int(agent_grid_pos[0]), int(agent_grid_pos[1])
        # 注意 cv2 坐标是 (x=col, y=row)
        cv2.circle(vis_map, (c, r), 3, (0, 0, 255), -1)
        # 如果提供了朝向角，画方向箭头
        # heading 角度约定：0° 朝右 (+col)，90° 朝下 (+row)，顺时针为正
        if agent_heading_deg is not None:
            arrow_len = 6  # 箭头长度（像素）
            rad = math.radians(agent_heading_deg)
            end_x = int(c + arrow_len * math.cos(rad))
            end_y = int(r + arrow_len * math.sin(rad))
            cv2.arrowedLine(vis_map, (c, r), (end_x, end_y), (0, 0, 255), 2) 
        
    # 5. 绘制当前目标 (绿色星星/X)
    if goal_grid_pos is not None:
        gr, gc = int(goal_grid_pos[0]), int(goal_grid_pos[1])
        cv2.drawMarker(vis_map, (gc, gr), (0, 255, 0), 
                       markerType=cv2.MARKER_STAR, markerSize=10, thickness=2)
    
    # 6. 绘制碰撞地图（不透明）
    if collision_map is not None and np.any(collision_map > 0):
        collision_mask = (collision_map > 0).astype(np.uint8)
        # RGB(247,178,199) → BGR(199,178,247)
        vis_map[collision_mask > 0] = [199, 178, 247]

    # 翻转一下，因为 cv2 默认原点在左上角，而地图逻辑有时会有差异，视情况调整
    # 这里通常不需要翻转，除非发现地图是倒着的
    return vis_map


def normalize_category_name(name):
    if not name:
        return ""
    return name.lower().replace("_", " ").strip()


def color_from_name(name):
    """为类别名生成稳定颜色。"""
    if not name:
        return (200, 200, 200)
    h = abs(hash(name)) % 0xFFFFFF
    r = (h >> 16) & 0xFF
    g = (h >> 8) & 0xFF
    b = h & 0xFF
    return (r, g, b)


def build_gt_topdown(sim, mapper, init_pose, goal_category):
    """生成全知 GT 语义鸟瞰图：对象占用区域 + 可通行/障碍背景。"""
    H = mapper.map_dim
    W = mapper.map_dim
    vis = np.zeros((H, W, 3), dtype=np.uint8)

    if sim.semantic_scene is None or not getattr(sim.semantic_scene, "objects", None):
        return vis

    goal_key = normalize_category_name(goal_category)

    # 背景：可通行/不可通行（基于 NavMesh）
    # 与 L3MVN 建图坐标一致: row ← -Habitat_X, col ← -Habitat_Z
    if sim.pathfinder is not None and sim.pathfinder.is_loaded:
        for r in range(H):
            x = init_pose[0] - (r - mapper.map_center) * mapper.map_res
            for c in range(W):
                z = init_pose[2] - (c - mapper.map_center) * mapper.map_res
                y = init_pose[1]
                if sim.pathfinder.is_navigable(mn.Vector3(x, y, z)):
                    vis[r, c] = (200, 200, 200)  # 可通行
                else:
                    vis[r, c] = (80, 80, 80)     # 障碍物/不可通行

    for obj in sim.semantic_scene.objects:
        try:
            cat_name = obj.category.name()
        except Exception:
            cat_name = None

        aabb = getattr(obj, "aabb", None)
        if aabb is None:
            continue

        # 尽量获取 AABB 的 world min/max
        bbox_min = getattr(aabb, "min", None)
        bbox_max = getattr(aabb, "max", None)
        if callable(bbox_min):
            bbox_min = bbox_min()
        if callable(bbox_max):
            bbox_max = bbox_max()

        if bbox_min is None or bbox_max is None:
            center = aabb.center
            if callable(center):
                center = center()
            if center is None:
                continue
            center = np.array(center, dtype=np.float32)
            bbox_min = center
            bbox_max = center

        bbox_min = np.array(bbox_min, dtype=np.float32)
        bbox_max = np.array(bbox_max, dtype=np.float32)

        rel_min = bbox_min - init_pose
        rel_max = bbox_max - init_pose

        r0, c0 = to_grid(rel_min, mapper.map_center, mapper.map_res, mapper.map_dim)
        r1, c1 = to_grid(rel_max, mapper.map_center, mapper.map_res, mapper.map_dim)

        r_min, r_max = sorted([r0, r1])
        c_min, c_max = sorted([c0, c1])

        r_min = max(0, min(H - 1, r_min))
        r_max = max(0, min(H - 1, r_max))
        c_min = max(0, min(W - 1, c_min))
        c_max = max(0, min(W - 1, c_max))

        color = (0, 255, 0) if normalize_category_name(cat_name) == goal_key else color_from_name(cat_name)
        vis[r_min:r_max + 1, c_min:c_max + 1] = color

    return vis