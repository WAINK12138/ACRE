import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

from utils.torch_utils import get_grid, ChannelPool
import utils.depth_utils as du


class Semantic_Mapping(nn.Module):

    """
    Semantic_Mapping
    功能：根据当前帧的RGBD图像和位姿信息，结合上一步的地图预测和位姿预测，生成当前帧的地图预测和楼梯预测，并根据当前帧的朝向信息修正位姿预测。
    输入：当前帧的RGBD图像、当前帧的位姿信息、上一步的地图预测、上一步的位姿预测、当前帧的朝向信息
    输出：当前帧的地图预测、当前帧的楼梯预测、当前帧的位姿预测
    主要步骤：
    1. 从RGBD图像中提取深度信息，并将其转换为点云数据。
    2. 将点云数据转换为以机器人为中心的坐标系，并根据位姿信息进行中心化处理。
    3. 将点云数据标准化，并将其与RGB图像的特征进行融合，生成一个特征图。
    4. 将特征图投影到一个三维网格上，生成一个体素表示。
    5. 从体素表示中提取不同高度范围的投影，生成地图预测和楼梯预测。
    6. 根据当前帧的朝向信息，对位姿预测进行修正，并生成旋转和平移的网格。
    7. 将地图预测和楼梯预测进行旋转和平移变换，生成最终的地图预测和楼梯预测。
    8. 返回最终的地图预测、楼梯预测和位姿预测。
    """

    def __init__(self, args):
        '''
        主要功能：初始化Semantic_Mapping类的属性，包括设备信息、屏幕尺寸、地图分辨率、地图大小、通道数、视觉范围、视野角度、位姿修正参数等。同时，初始化一些用于特征提取和投影的张量，以及一个用于生成楼梯掩码的函数。
        输入：args - 包含各种参数的对象，如设备信息、屏幕尺寸、地图分辨率、地图大小、通道数、视觉范围、视野角度、位姿修正参数等。
        输出：无
        '''


        super(Semantic_Mapping, self).__init__()

        self.device = args.device
        self.screen_h = args.frame_height
        self.screen_w = args.frame_width
        self.resolution = args.map_resolution
        self.z_resolution = args.map_resolution
        self.map_size_cm = args.map_size_cm // args.global_downscaling
        self.n_channels = 3
        self.vision_range = args.vision_range
        self.dropout = 0.5
        self.fov = args.hfov
        self.du_scale = args.du_scale
        # 阈值参数已禁用（Max Pooling + 贝叶斯更新不需要）
        # self.cat_pred_threshold = args.cat_pred_threshold
        # self.exp_pred_threshold = args.exp_pred_threshold
        # self.map_pred_threshold = args.map_pred_threshold
        self.num_sem_categories = args.num_sem_categories

        self.max_height = int(200 / self.z_resolution)
        self.min_height = int(-40 / self.z_resolution)
        self.agent_height = args.camera_height * 100.
        self.min_obstacle_height = getattr(args, 'min_obstacle_height', 5)  # 单位: cm
        self.obstacle_max_height_above_agent = getattr(args, 'obstacle_max_height_above_agent', 100)  # 单位: cm
        self.downward_drop_height = getattr(args, 'downward_drop_height', -20)  # 向下楼梯检测高度阈值（单位：cm，负值表示低于机器人）
        self.downward_drop_range = getattr(args, 'downward_drop_range', 200.0)  # 向下楼梯检测距离范围（单位：cm）
        self.wall_height_threshold = getattr(args, 'wall_height_threshold', 100)  # 单位: cm
        self.shift_loc = [self.vision_range *
                          self.resolution // 2, 0, np.pi / 2.0]
        self.camera_matrix = du.get_camera_matrix(
            self.screen_w, self.screen_h, self.fov)

        self.pool = ChannelPool(1)

        vr = self.vision_range

        self.init_grid = torch.zeros(
            args.num_processes, 1 + self.num_sem_categories, vr, vr,
            self.max_height - self.min_height
        ).float().to(self.device)
        self.feat = torch.ones(
            args.num_processes, 1 + self.num_sem_categories,
            self.screen_h // self.du_scale * self.screen_w // self.du_scale
        ).float().to(self.device)


        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # 楼梯检测功能已禁用（单层场景不需要）
        # self.stair_mask_radius = 30
        # self.stair_mask = self.get_mask(self.stair_mask_radius).to(self.device)

    def forward(self, obs, pose_obs, maps_last, poses_last, eve_angle):
        '''
        功能：根据当前帧的RGBD图像和位姿信息，结合上一步的地图预测和位姿预测，生成当前帧的地图预测和楼梯预测，并根据当前帧的朝向信息修正位姿预测。
        输入：obs - 当前帧的RGBD图像；
        pose_obs - 当前帧的位姿信息；
        maps_last - 上一步的地图预测；
        poses_last - 上一步的位姿预测；
        eve_angle - 当前帧的朝向信息。
        输出：translated - 当前帧的地图预测；
        map_pred - 当前帧的地图预测；
        map_pred_stair - 当前帧的楼梯预测；
        current_poses - 当前帧的位姿预测
        '''

        bs, c, h, w = obs.size()
        depth = obs[:, 3, :, :]

        point_cloud_t = du.get_point_cloud_from_z_t(
            depth, self.camera_matrix, self.device, scale=self.du_scale)

        agent_view_t = du.transform_camera_view_t(
            point_cloud_t, self.agent_height, eve_angle, self.device)

        agent_view_centered_t = du.transform_pose_t(
            agent_view_t, self.shift_loc, self.device)

        max_h = self.max_height
        min_h = self.min_height
        xy_resolution = self.resolution
        z_resolution = self.z_resolution
        vision_range = self.vision_range
        XYZ_cm_std = agent_view_centered_t.float()
        XYZ_cm_std[..., :2] = (XYZ_cm_std[..., :2] / xy_resolution)
        XYZ_cm_std[..., :2] = (XYZ_cm_std[..., :2] -
                               vision_range // 2.) / vision_range * 2.
        XYZ_cm_std[..., 2] = XYZ_cm_std[..., 2] / z_resolution
        XYZ_cm_std[..., 2] = (XYZ_cm_std[..., 2] -
                              (max_h + min_h) // 2.) / (max_h - min_h) * 2.
        self.feat[:, 1:, :] = nn.AvgPool2d(self.du_scale)(
            obs[:, 4:, :, :]
        ).view(bs, c - 4, h // self.du_scale * w // self.du_scale)

        XYZ_cm_std = XYZ_cm_std.permute(0, 3, 1, 2)
        XYZ_cm_std = XYZ_cm_std.view(XYZ_cm_std.shape[0],
                                     XYZ_cm_std.shape[1],
                                     XYZ_cm_std.shape[2] * XYZ_cm_std.shape[3])

        voxels = du.splat_feat_nd(
            self.init_grid * 0., self.feat, XYZ_cm_std).transpose(2, 3)

        min_z = int(self.min_obstacle_height / z_resolution - min_h) # 配置化障碍物最低高度，避免地面反射等干扰
        max_z = int((self.agent_height + self.obstacle_max_height_above_agent) / z_resolution - min_h) # 超过机器人高度obstacle_max_height_above_agent cm以上的点不考虑为有效障碍物，避免头顶吊灯等干扰
        mid_z = int(self.agent_height / z_resolution - min_h)

        # ========== 3D 体素投影到 2D 地图 ==========
        # 语义通道先按“命中数”归一化，避免低置信度因像素累加被放大
        eps = 1e-6
        voxels_count = voxels[:, 0:1, :, :, :]
        voxels_sem = voxels[:, 1:, :, :, :]
        voxels_sem_prob = torch.where(
            voxels_count > 0,
            voxels_sem / (voxels_count + eps),
            torch.zeros_like(voxels_sem),
        )

        # 根据你的文档：单帧内沿高度轴取最大值（Max Pooling）
        # 几何/探索层使用计数体素，语义层使用归一化后的概率体素
        agent_height_proj = voxels[..., min_z:max_z].max(dim=4)[0]  # ch0 为计数, ch1+ 先占位
        agent_height_proj_sem = voxels_sem_prob[..., min_z:max_z].max(dim=4)[0]
        # agent_height_stair_proj = voxels[..., mid_z-5:mid_z].sum(4)  # 楼梯投影已禁用
        all_height_proj = voxels.max(dim=4)[0]  # 全部高度也取 Max

        # 墙壁通道：投影高度范围 [wall_height_threshold, agent_height+obstacle_max_height_above_agent)，与障碍物通道上限一致
        wall_min_z = int(self.wall_height_threshold / z_resolution - min_h)
        wall_agent_proj = voxels[..., wall_min_z:max_z].max(dim=4)[0]

        fp_map_pred = agent_height_proj[:, 0:1, :, :]
        fp_exp_pred = all_height_proj[:, 0:1, :, :]
        # fp_stair_pred = agent_height_stair_proj[:, 0:1, :, :]  # 楼梯预测已禁用
        
        # ========== 向下楼梯检测 ==========
        # 将高度低于 downward_drop_height（默认 -20cm）的点投影到 2D 并标记为障碍物
        # 这些区域表示地面向下明显凹陷（楼梯向下），机器人不应驶入
        drop_z_idx = int(self.downward_drop_height / z_resolution - min_h)
        if drop_z_idx > 0:
            drop_proj = voxels[..., :drop_z_idx].max(dim=4)[0]  # [bs, feat_dim, vr, vr]
            drop_proj = drop_proj[:, 0:1, :, :]  # 计数通道（原始计数值）
            # 计数阈值：需要至少 5 个低体素点才标记为障碍物，过滤深度噪声
            drop_proj = (drop_proj > 3.0).float()
            # 距离遮罩：只保留智能体周围 downward_drop_range 范围内的检测结果
            # 避免将远处自然地形凹陷误检为向下楼梯
            if self.downward_drop_range > 0:
                vr = self.vision_range
                # 每个栅格对应的物理尺寸（cm/pixel）
                res = self.resolution
                # 生成距离网格：计算每个栅格中心到智能体（地图中心）的物理距离
                y_grid, x_grid = torch.meshgrid(
                    torch.arange(vr, device=drop_proj.device, dtype=torch.float32),
                    torch.arange(vr, device=drop_proj.device, dtype=torch.float32),
                    indexing='ij'
                )
                # 注意：经过 transform_pose_t 的 shift_loc = [vr*res//2, 0, π/2] 后，
                # 机器人投影到栅格的行=0, 列=(vr-1)/2，而非栅格几何中心。
                center_x = (vr - 1) / 2.0   # 机器人列位置
                center_y = 0.0               # 机器人行位置（上边缘）
                dist_grid = torch.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2) * res
                dist_mask = (dist_grid <= self.downward_drop_range).float()  # [vr, vr]
                # 扩展为 [1, 1, vr, vr] 以匹配 drop_proj 维度
                drop_proj = drop_proj * dist_mask.unsqueeze(0).unsqueeze(0)
            # 与障碍物预测取 Max 融合，标记为不可通行
            fp_map_pred = torch.max(fp_map_pred, drop_proj)

        
        fp_map_pred = torch.clamp(fp_map_pred, min=0.0, max=1.0)
        # fp_stair_pred = torch.clamp(fp_stair_pred, min=0.0, max=1.0)  # 楼梯钳制已禁用
        fp_exp_pred = torch.clamp(fp_exp_pred, min=0.0, max=1.0)

        pose_pred = poses_last

        agent_view = torch.zeros(bs, c,
                                 self.map_size_cm // self.resolution,
                                 self.map_size_cm // self.resolution
                                 ).to(self.device)

        x1 = self.map_size_cm // (self.resolution * 2) - self.vision_range // 2
        x2 = x1 + self.vision_range
        y1 = self.map_size_cm // (self.resolution * 2)
        y2 = y1 + self.vision_range
        agent_view[:, 0:1, y1:y2, x1:x2] = fp_map_pred
        agent_view[:, 1:2, y1:y2, x1:x2] = fp_exp_pred
        agent_view[:, 2:3, y1:y2, x1:x2] = torch.clamp(
            wall_agent_proj[:, 0:1, :, :],
            min=0.0, max=1.0)
        agent_view[:, 4:, y1:y2, x1:x2] = torch.clamp(
            agent_height_proj_sem,
            min=0.0, max=1.0)

        # 楼梯视图处理已禁用
        # agent_view_stair = agent_view.clone().detach()
        # agent_view_stair[:, 0:1, y1:y2, x1:x2] = fp_stair_pred

        corrected_pose = pose_obs

        def get_new_pose_batch(pose, rel_pose_change):
            '''
            功能：根据当前帧的位姿信息和相对位姿变化，计算新的位姿信息。
            输入：pose - 当前帧的位姿信息；
            rel_pose_change - 相对位姿变化。
            输出：新的位姿信息。
            '''

            pose[:, 1] += rel_pose_change[:, 0] * \
                torch.sin(pose[:, 2] / 57.29577951308232) \
                + rel_pose_change[:, 1] * \
                torch.cos(pose[:, 2] / 57.29577951308232)
            pose[:, 0] += rel_pose_change[:, 0] * \
                torch.cos(pose[:, 2] / 57.29577951308232) \
                - rel_pose_change[:, 1] * \
                torch.sin(pose[:, 2] / 57.29577951308232)
            pose[:, 2] += rel_pose_change[:, 2] * 57.29577951308232

            pose[:, 2] = torch.fmod(pose[:, 2] - 180.0, 360.0) + 180.0
            pose[:, 2] = torch.fmod(pose[:, 2] + 180.0, 360.0) - 180.0

            return pose

        current_poses = get_new_pose_batch(poses_last, corrected_pose)
        st_pose = current_poses.clone().detach()

        st_pose[:, :2] = - (st_pose[:, :2]
                            * 100.0 / self.resolution
                            - self.map_size_cm // (self.resolution * 2)) /\
            (self.map_size_cm // (self.resolution * 2))
        st_pose[:, 2] = 90. - (st_pose[:, 2])

        rot_mat, trans_mat = get_grid(st_pose, agent_view.size(),
                                      self.device)

        rotated = F.grid_sample(agent_view, rot_mat, align_corners=True)
        translated = F.grid_sample(rotated, trans_mat, align_corners=True)

        # translated[:, 18:19, :, :] = -self.max_pool(-translated[:, 18:19, :, :])

        diff_ob_ex = translated[:, 1:2, :, :] - self.max_pool(translated[:, 0:1, :, :])

        diff_ob_ex[diff_ob_ex>0.8] = 1.0
        diff_ob_ex[diff_ob_ex!=1.0] = 0.0

        # ========== 混合地图更新策略 ==========
        # 障碍物通道：双向贝叶斯更新（可增可减，支持动态障碍物移除）
        # 可通行通道：Max 融合（原始 L3MVN 方法）
        # 语义通道：贝叶斯对数几率更新
        
        map_pred = translated.clone()  # 先初始化为当前观测
        epsilon = 1e-6  # 数值稳定性
        
        # ----- 障碍物通道 (ch 0): 双向贝叶斯更新 -----
        # 改进：支持障碍物的增加和移除，适应动态环境变化
        maps_last_ob = maps_last[:, 0:1, :, :]
        translated_ob = translated[:, 0:1, :, :]
        
        # 识别未探索区域（只看已探索通道）
        unexplored_mask = (maps_last[:, 1:2, :, :] < 0.01).float()
        explored_mask = 1.0 - unexplored_mask
        
        # 【未探索区域】直接使用当前观测
        map_pred_ob_direct = translated_ob * unexplored_mask
        
        # 【已探索区域】用已探索通道判断是否有有效观测
        # 已探索通道 >= 0.1 表示传感器确实看到了这个区域
        current_has_valid_obs = (translated[:, 1:2, :, :] >= 0.1).float()
        update_mask = explored_mask * current_has_valid_obs
        
        # 钳制到 (epsilon, 1-epsilon) 避免对数奇点
        maps_last_ob_safe = torch.clamp(maps_last_ob, min=epsilon, max=1.0-epsilon)
        translated_ob_safe = torch.clamp(translated_ob, min=epsilon, max=1.0-epsilon)
        
        # 计算对数几率并更新（双向：障碍物检测时增强，可通行检测时减弱）
        logit_old_ob = torch.log(maps_last_ob_safe / (1.0 - maps_last_ob_safe))
        logit_curr_ob = torch.log(translated_ob_safe / (1.0 - translated_ob_safe))
        logit_new_ob = logit_old_ob + logit_curr_ob
        
        # Sigmoid 还原为概率
        map_pred_ob_bayes = torch.sigmoid(logit_new_ob)
        
        # 组合：已探索且有有效观测的用贝叶斯，其他保持原样
        map_pred_ob_keep_old = maps_last_ob * (1.0 - update_mask)
        map_pred_ob = map_pred_ob_bayes * update_mask + map_pred_ob_keep_old + map_pred_ob_direct
        
        map_pred[:, 0:1, :, :] = map_pred_ob
        
        # ----- 已探索通道 (ch 1): Max 融合 -----
        maps2_ex = torch.cat((maps_last[:, 1:2].unsqueeze(1), 
                               translated[:, 1:2].unsqueeze(1)), 1)
        map_pred_ex, _ = torch.max(maps2_ex, 1)
        map_pred[:, 1:2, :, :] = map_pred_ex
        
        # ----- 墙壁通道 (ch 2): 双向贝叶斯更新（与障碍物通道相同）-----
        maps_last_wall = maps_last[:, 2:3, :, :]
        translated_wall = translated[:, 2:3, :, :]
        
        # 未探索区域直接使用当前观测
        unexplored_mask_wall = (maps_last[:, 1:2, :, :] < 0.01).float()
        explored_mask_wall = 1.0 - unexplored_mask_wall
        map_pred_wall_direct = translated_wall * unexplored_mask_wall
        
        # 已探索且有有效观测的区域做贝叶斯
        current_has_valid_obs_wall = (translated[:, 1:2, :, :] >= 0.1).float()
        update_mask_wall = explored_mask_wall * current_has_valid_obs_wall
        
        maps_last_wall_safe = torch.clamp(maps_last_wall, min=epsilon, max=1.0-epsilon)
        translated_wall_safe = torch.clamp(translated_wall, min=epsilon, max=1.0-epsilon)
        
        logit_old_wall = torch.log(maps_last_wall_safe / (1.0 - maps_last_wall_safe))
        logit_curr_wall = torch.log(translated_wall_safe / (1.0 - translated_wall_safe))
        logit_new_wall = logit_old_wall + logit_curr_wall
        map_pred_wall_bayes = torch.sigmoid(logit_new_wall)
        
        map_pred_wall_keep_old = maps_last_wall * (1.0 - update_mask_wall)
        map_pred_wall = map_pred_wall_bayes * update_mask_wall + map_pred_wall_keep_old + map_pred_wall_direct
        map_pred[:, 2:3, :, :] = map_pred_wall
        
        # ----- 语义通道 (ch 5+): 贝叶斯更新 -----
        if maps_last.shape[1] > 4:  # 确保有语义通道（ch 0-4 为基础通道，ch 4+ 为语义）
            epsilon = 1e-6  # 数值稳定性
            
            # 提取语义通道
            maps_last_sem = maps_last[:, 4:, :, :]
            translated_sem = translated[:, 4:, :, :]
            
            # 识别未探索区域（旧地图接近 0）
            unexplored_mask = (maps_last_sem < 0.01).float()
            explored_mask = 1.0 - unexplored_mask
            
            # 【未探索区域】直接使用当前观测（不做贝叶斯更新）
            map_pred_sem_direct = translated_sem * unexplored_mask
            
            # 【已探索区域】贝叶斯更新：保留旧信息 + 累加新证据
            # 只对已探索且当前也有观测的区域进行更新
            current_has_observation = (translated_sem >= 0.01).float()
            update_mask = explored_mask * current_has_observation
            
            # 钳制到 (epsilon, 1-epsilon) 避免对数奇点
            maps_last_safe = torch.clamp(maps_last_sem, min=epsilon, max=1.0-epsilon)
            translated_safe = torch.clamp(translated_sem, min=epsilon, max=1.0-epsilon)
            
            # 计算对数几率
            logit_old = torch.log(maps_last_safe / (1.0 - maps_last_safe))
            logit_curr = torch.log(translated_safe / (1.0 - translated_safe))
            
            # 贝叶斯更新（先验=0.5，logit_prior=0）
            logit_new = logit_old + logit_curr
            
            # Sigmoid 还原为概率
            map_pred_sem_bayes = torch.sigmoid(logit_new)
            
            # 组合：已探索且有新观测的用贝叶斯，其他保持原样
            map_pred_sem_keep_old = maps_last_sem * (1.0 - update_mask)
            map_pred_sem = map_pred_sem_bayes * update_mask + map_pred_sem_keep_old + map_pred_sem_direct
        
            # 写回地图
            map_pred[:, 4:, :, :] = map_pred_sem
        
        # ----- 过去轨迹 (ch 3): 直接用新值 -----
        if maps_last.shape[1] > 3:
            map_pred[:, 3:4, :, :] = translated[:, 3:4, :, :]

        for i in range(eve_angle.shape[0]):
            if eve_angle[i] == 0:
                map_pred[i, 0:1, :, :][diff_ob_ex[i] == 1.0] = 0.0

        # ========== 楼梯检测功能已禁用 ==========
        # stairs view
        # rot_mat_stair, trans_mat_stair = get_grid(st_pose, agent_view_stair.size(),
        #                               self.device)

        # rotated_stair = F.grid_sample(agent_view_stair, rot_mat_stair, align_corners=True)
        # translated_stair = F.grid_sample(rotated_stair, trans_mat_stair, align_corners=True)

        # stair_mask = torch.zeros(self.map_size_cm // self.resolution, self.map_size_cm // self.resolution).to(self.device)

        # s_y = int(current_poses[0][1]*100/5)
        # s_x = int(current_poses[0][0]*100/5)
        # limit_up = self.map_size_cm // self.resolution - self.stair_mask_radius - 1
        # limit_be = self.stair_mask_radius
        # if s_y > limit_up:
        #     s_y = limit_up
        # if s_y < self.stair_mask_radius:
        #     s_y = self.stair_mask_radius
        # if s_x > limit_up:
        #     s_x = limit_up
        # if s_x < self.stair_mask_radius:
        #     s_x = self.stair_mask_radius
        # stair_mask[int(s_y-self.stair_mask_radius):int(s_y+self.stair_mask_radius), int(s_x-self.stair_mask_radius):int(s_x+self.stair_mask_radius)] = self.stair_mask

        # translated_stair[0, 0:1, :, :] *= stair_mask
        # translated_stair[0, 1:2, :, :] *= stair_mask

        # # translated_stair[:, 13:14, :, :] = -self.max_pool(-translated_stair[:, 13:14, :, :])

        # diff_ob_ex = translated_stair[:, 1:2, :, :] - translated_stair[:, 0:1, :, :]

        # diff_ob_ex[diff_ob_ex>0.8] = 1.0
        # diff_ob_ex[diff_ob_ex!=1.0] = 0.0

        # maps3 = torch.cat((maps_last.unsqueeze(1), translated_stair.unsqueeze(1)), 1)

        # map_pred_stair, _ = torch.max(maps3, 1)

        # for i in range(eve_angle.shape[0]):
        #     if eve_angle[i] == 0:
        #         map_pred_stair[i, 0:1, :, :][diff_ob_ex[i] == 1.0] = 0.0
        # ========================================

        return translated, map_pred, current_poses


    def get_mask(self, step_size):
        '''
        功能：生成一个圆形的掩码，用于在地图上标记楼梯区域。
        输入：step_size - 圆的半径，单位为像素。
        输出：mask - 一个二维张量，大小为 (2 * step_size, 2 * step_size)，其中圆形区域内的值为1，其他区域的值为0。
        '''
        size = int(step_size) * 2
        mask = torch.zeros(size, size)
        for i in range(size):
            for j in range(size):
                if ((i + 0.5) - (size // 2)) ** 2 + \
                ((j + 0.5) - (size // 2)) ** 2 <= \
                        step_size ** 2:
                    mask[i, j] = 1
        return mask


class FeedforwardNet(nn.Module):
    '''
    功能：一个简单的前馈神经网络，用于处理输入特征并生成输出预测。
    输入：input_dim - 输入特征的维度；
    output_dim - 输出预测的维度。
    输出：网络的输出预测，维度为 output_dim。
    结构：该网络由三个线性层组成，每个线性层后面都跟着一个批归一化层和一个ReLU激活函数。最后一层线性层直接输出预测结果，没有激活函数。
    '''

    def __init__(self, input_dim, output_dim):
        super(FeedforwardNet, self).__init__()
        """ self.layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, output_dim),
        ) """
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, output_dim),
        )

    def forward(self, x):
        return self.layers(x)
