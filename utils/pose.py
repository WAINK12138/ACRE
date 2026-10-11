import numpy as np


def get_l2_distance(x1, x2, y1, y2):
    """
    Computes the L2 distance between two points.
    """
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def get_rel_pose_change(pos2, pos1):
    '''
    功能: 计算从 pos1 到 pos2 的相对位姿变化 (dx, dy, do)，其中 dx 和 dy 是在 pos1 的坐标系下的平移，do 是朝向变化。  
    输入: pos1 和 pos2   
    输出: 相对位姿变化 
    '''

    x1, y1, o1 = pos1
    x2, y2, o2 = pos2

    theta = np.arctan2(y2 - y1, x2 - x1) - o1
    dist = get_l2_distance(x1, x2, y1, y2)
    dx = dist * np.cos(theta)
    dy = dist * np.sin(theta)
    do = o2 - o1

    return dx, dy, do


def get_sim_location(agent_state):
    """
    将 Habitat agent_state 转换为 L3MVN 的 (x, y, o) 格式。
    与 L3MVN objectgoal_env.py 中的 get_sim_location 一致。
    """
    import quaternion as qt

    x = -agent_state.position[2]
    y = -agent_state.position[0]
    axis = qt.as_euler_angles(agent_state.rotation)[0]
    if (axis % (2 * np.pi)) < 0.1 or (axis % (2 * np.pi)) > 2 * np.pi - 0.1:
        o = qt.as_euler_angles(agent_state.rotation)[1]
    else:
        o = 2 * np.pi - qt.as_euler_angles(agent_state.rotation)[1]
    if o > np.pi:
        o -= 2 * np.pi
    return x, y, o
