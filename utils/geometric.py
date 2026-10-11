"""几何工具函数：位姿朝向解析与坐标系转换。"""
# utils/geometric.py
import numpy as np
import quaternion

def to_grid(position, map_center, resolution, map_dim):
    """
    世界坐标 (x, y, z) -> 地图网格坐标 (r, c)
    注意: Habitat 的 Y 是高度，X/Z 是平面
    与 L3MVN get_sim_location 保持一致:
      L3MVN x = -Habitat_Z  -> 地图列 (W)
      L3MVN y = -Habitat_X  -> 地图行 (H)
    """
    x, y, z = position

    r = int((-x / resolution) + map_center)   # 行 ← -Habitat_X (= L3MVN y)
    c = int((-z / resolution) + map_center)   # 列 ← -Habitat_Z (= L3MVN x)

    # 边界保护
    r = np.clip(r, 0, map_dim - 1)
    c = np.clip(c, 0, map_dim - 1)
    return r, c