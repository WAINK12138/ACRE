import numpy as np
import skimage.morphology
import skimage.measure
import cv2
import torch
from ultralytics import FastSAM

from utils.l3mvn_mapping import Semantic_Mapping
import utils.pose as pu


class MapArgs:
    """构造 L3MVN 原版 Semantic_Mapping 需要的完整配置参数集"""
    def __init__(self, config, num_sem_categories):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.frame_height = config['simulator']['resolution'][0]  # 帧高度
        self.frame_width = config['simulator']['resolution'][1]   # 帧宽度
        self.map_resolution = int(config['mapping']['resolution'] * 100)  # 5 (cm/pixel)
        self.map_size_cm = int(config['mapping']['map_size_meters'] * 100)  # 4000 (cm)
        self.vision_range = int(config['mapping']['vision_range'] * 100 / self.map_resolution)  # 60
        self.hfov = config['simulator']['fov']  # 相机水平视场角
        self.du_scale = 1  # 深度上采样因子
        self.camera_height = config['simulator']['camera_height']  # 机器人默认身高
        self.min_obstacle_height = config['mapping'].get('min_obstacle_height', 5)  # 障碍物最低高度阈值（厘米）
        self.obstacle_max_height_above_agent = config['mapping'].get('obstacle_max_height_above_agent', 100)  # 障碍物最大高度（厘米，相对机器人高度）
        self.downward_drop_height = config['mapping'].get('downward_drop_height', -20)  # 向下楼梯检测高度阈值（厘米）
        self.downward_drop_range = config['mapping'].get('downward_drop_range', 2.0) * 100.0  # 向下楼梯检测距离范围（厘米）
        self.depth_min = config['mapping'].get('depth_min', 0.5)  # 深度最小值 (m)
        self.depth_max = config['mapping'].get('depth_max', 5.0)  # 深度最大值 (m)
        self.fastsam_weights = config['mapping'].get('fastsam_weights', 'FastSAM-x.pt')  # FastSAM 权重文件
        self.fastsam_conf = config['mapping'].get('fastsam_conf', 0.4)  # FastSAM prompt 推理置信度
        self.fastsam_device = config['simulator'].get('gpu_device_id', 0) if torch.cuda.is_available() else 'cpu'  # FastSAM 运行设备
        # L3MVN 原版必需参数
        self.global_downscaling = 1  # 不做下采样，直接使用全分辨率地图
        self.num_sem_categories = num_sem_categories  # 语义类别数
        self.num_processes = 1  # 单进程


class SemanticMappingModule:
    def __init__(self, config):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.map_resolution = int(config['mapping']['resolution'] * 100)  # 5 (cm/pixel)
        self.map_size_cm = int(config['mapping']['map_size_meters'] * 100)  # 4000 (cm)
        self.map_dim = self.map_size_cm // self.map_resolution  # 800x800 栅格地图大小
        self.map_center = self.map_dim // 2  # 地图中心
        self.map_res = config['mapping']['resolution']  # 0.05 (m/pixel)
        self.frontier_min_cluster_size = int(config['mapping'].get('min_cluster_size', 10))  # 前沿点聚类最小有效像素数
        mapping_cfg = config.get('mapping', {})
        self.use_fastsam = bool(mapping_cfg.get('use_fastsam', True))
        self.resolve_sofa_chair_conflict = bool(mapping_cfg.get('resolve_sofa_chair_conflict', True))
        self.use_mask_depth_quantile = bool(mapping_cfg.get('use_mask_depth_quantile', True))
        self.mask_depth_quantile_low = float(mapping_cfg.get('mask_depth_quantile_low', 0.05))
        self.mask_depth_quantile_high = float(mapping_cfg.get('mask_depth_quantile_high', 0.95))
        self.mask_depth_min_pixels = int(mapping_cfg.get('mask_depth_min_pixels', 50))
        self.min_valid_depth_ratio = float(mapping_cfg.get('min_valid_depth_ratio', 0.2))
        self.use_mask2former = bool(mapping_cfg.get('use_mask2former', False))
        self.mask2former_model_name = mapping_cfg.get(
            'mask2former_model', 'facebook/mask2former-swin-base-coco-panoptic'
        )
        self.mask2former_min_pixels = int(mapping_cfg.get('mask2former_min_pixels', 50))
        self.mask2former_use_box = bool(mapping_cfg.get('mask2former_use_box', True))
        self.mask2former_model = None
        self.mask2former_processor = None
        self.mask2former_label_to_id = None
        self.mask2former_label_alias = {
            'tv_monitor': 'tv',
            'tv': 'tv',
            'television': 'tv',
            'sofa': 'couch',
            'couch': 'couch',
            'bed': 'bed',
            'chair': 'chair',
            'plant': 'potted plant',
            'potted_plant': 'potted plant',
            'potted plant': 'potted plant',
            'toilet': 'toilet',
        }

        self.num_prompts = 0  # 当前提示词数量
        self.prompt_list = []  # 当前提示词字符串列表（用于查找 sofa/chair 等通道索引）
        self.mapper = None  # L3MVN Semantic_Mapping 模型
        self.args = None  # MapArgs 配置对象
        self.fastsam_model = None  # FastSAM 分割模型

        self.global_map = None  # 全局地图张量，形状 (1, 4+num_prompts, map_dim, map_dim)
        self.global_pose = None  # 全局位姿张量，形状 (1, 3)
        self.last_pose = None  # 上一帧位姿

        self.grid_map = None  # 栅格地图 (ndarray)，形状 (3+num_prompts, map_dim, map_dim)
        self.init_pose = None  # 初始位姿

    def reset(self, num_classes, prompt_list=None):
        '''
        功能: 重置地图模块状态，初始化全局地图和位姿
        输入: num_classes - 当前目标类别的提示词数量 (决定语义通道数)
              prompt_list - 提示词字符串列表（可选），用于 sofa/chair 等冲突检测
        输出: 无
        '''
        self.num_prompts = num_classes
        self.prompt_list = prompt_list if prompt_list is not None else []
        # L3MVN 地图通道: [obstacle, explored, wall, past_locs, sem_0, ..., sem_N-1]
        # 共 4 + num_sem_categories 个通道
        # 我们的 obs 通道: [rgb(3), depth(1), sem(num_prompts)] = 4 + num_prompts
        # L3MVN 的 agent_view 通道数 = obs 通道数 = c
        # 其中 channel 0 = obstacle, 1 = explored, 2 = wall, 3 = past_locs, 4: = 语义
        # 所以 num_sem_categories = num_prompts
        self.args = MapArgs(self.cfg, self.num_prompts)  # 构造 L3MVN 原版 Semantic_Mapping 需要的完整配置
        self.mapper = Semantic_Mapping(self.args).to(self.device)  # 初始化 L3MVN 原版 Semantic_Mapping 模型
        self.mapper.eval()  # 设置评估模式

        if self.use_fastsam and self.fastsam_model is None:
            self.fastsam_model = FastSAM(self.args.fastsam_weights)  # 初始化 FastSAM 模型

        if self.use_mask2former and self.mask2former_model is None:
            try:
                from transformers import (
                    Mask2FormerForUniversalSegmentation,
                    Mask2FormerImageProcessor,
                )
            except Exception as e:
                print(f"[Mapping] Mask2Former 初始化失败：{e}，回退到 FastSAM/框掩码")
                self.use_mask2former = False
            else:
                self.mask2former_processor = Mask2FormerImageProcessor.from_pretrained(
                    self.mask2former_model_name
                )
                self.mask2former_model = Mask2FormerForUniversalSegmentation.from_pretrained(
                    self.mask2former_model_name
                ).to(self.device)
                self.mask2former_model.eval()
                self.mask2former_label_to_id = {
                    str(v).lower(): int(k)
                    for k, v in self.mask2former_model.config.id2label.items()
                }

        nc = 4 + self.num_prompts  # L3MVN 原版通道数
        self.global_map = torch.zeros(1, nc, self.map_dim, self.map_dim).to(self.device)  # 初始化全局地图为全零
        self.global_pose = torch.zeros(1, 3).to(self.device)  # 初始位姿 [x, y, orientation]
        self.global_pose[0, :2] = self.map_size_cm / 100.0 / 2.0  # 初始位置设为地图中心（单位：米）

        self.grid_map = np.zeros((3 + self.num_prompts, self.map_dim, self.map_dim), dtype=np.float32)  # 初始化栅格地图
        self.last_pose = None  # 重置上一帧位姿
        self.init_pose = None  # 重置初始位姿

    def reset_map(self):
        """清空地图数据（用于碰撞/replan超限后重建），保留位姿和模型不变"""
        self.global_map.fill_(0.)
        self.grid_map.fill(0.)

    def _get_relative_pose(self, agent_state):
        """
        功能：使用 L3MVN 原版逻辑计算相对位姿变化   
        输入: agent_state - Habitat agent state (含 position 和 rotation)   
        输出：相对于上一步的位姿变化 [dx, dy, do]
        """
        curr_sim_pose = pu.get_sim_location(agent_state)

        if self.last_pose is None:
            self.last_pose = curr_sim_pose
            return [0.0, 0.0, 0.0]

        dx, dy, do = pu.get_rel_pose_change(curr_sim_pose, self.last_pose)
        self.last_pose = curr_sim_pose
        return [dx, dy, do]

    @staticmethod
    def _bbox_iou(box_a, box_b):
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = max(float(box_a[2]) - float(box_a[0]), 0.0) * max(float(box_a[3]) - float(box_a[1]), 0.0)
        area_b = max(float(box_b[2]) - float(box_b[0]), 0.0) * max(float(box_b[3]) - float(box_b[1]), 0.0)
        return float(inter / (area_a + area_b - inter + 1e-6))

    @staticmethod
    def _mask_to_bbox(mask):
        ys, xs = np.where(mask > 0.5)
        if xs.size == 0 or ys.size == 0:
            return None
        return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)

    def _get_mask2former_sem_seg(self, rgb_img):
        '''
        功能: 使用 Mask2Former 对输入 RGB 图像进行语义分割，获取语义分割结果    
        输入: rgb_img - RGB 图像 (H, W, 3)      
        输出: 语义分割结果 (H, W)，每个像素值为类别 ID，如果分割失败则返回 None
        '''
        if not self.use_mask2former or self.mask2former_model is None:
            return None

        inputs = self.mask2former_processor(images=rgb_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.mask2former_model(**inputs)

        sem_seg = self.mask2former_processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[rgb_img.shape[:2]],
        )
        if not sem_seg:
            return None
        return sem_seg[0].detach().cpu().numpy()

    def _map_label_to_mask2former_id(self, det_label: str):
        '''
        功能: 将检测类别标签映射到 Mask2Former 的语义类别 ID    
        输入: det_label - 检测类别标签字符串 (如 "chair")    
        输出: 对应的 Mask2Former 类别 ID（整数），如果无法映射则返回 None
        '''
        if self.mask2former_label_to_id is None:
            return None

        key = det_label.strip().lower()
        candidates = [key, key.replace("_", " "), key.replace("-", " ")]
        for cand in candidates:
            mapped = self.mask2former_label_alias.get(cand, cand)
            mapped = mapped.strip().lower()
            if mapped in self.mask2former_label_to_id:
                return self.mask2former_label_to_id[mapped]
        return None

    def _get_mask2former_mask(self, sem_seg, box_xyxy, det_label: str):
        '''
        功能: 从 Mask2Former 的语义分割结果中提取与输入检测框和类别对应的物体掩码    
        输入: sem_seg - Mask2Former 语义分割结果 (H, W)，box_xyxy - 检测框坐标 [x1, y1, x2, y2]，det_label - 检测类别标签字符串    
        输出: 物体掩码 (H, W)，值为0或1，如果提取失败则返回 None
        '''
        if sem_seg is None:
            return None

        class_id = self._map_label_to_mask2former_id(det_label)
        if class_id is None:
            return None

        mask = (sem_seg == class_id).astype(np.float32)
        if self.mask2former_use_box:
            h, w = mask.shape[:2]
            x1, y1, x2, y2 = map(int, box_xyxy)
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h, y2))
            if x1 >= x2 or y1 >= y2:
                return None
            masked = np.zeros_like(mask)
            masked[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
            mask = masked

        if np.count_nonzero(mask) < self.mask2former_min_pixels:
            return None
        return mask

    def _predict_fastsam_mask(self, rgb_img, box_xyxy, det_label=None):
        '''
        功能: 使用 FastSAM 对给定的检测框进行分割，获取物体的精确像素掩码   
        输入: rgb_img - RGB 图像 (H, W, 3), box_xyxy - 检测框坐标 [x1, y1, x2, y2], det_label - 检测类别名
        输出: 物体掩码 (H, W)，值为0或1，如果分割失败则返回 None
        '''

        # 若禁用 FastSAM，则直接使用检测框作为掩码
        if not self.use_fastsam:
            h, w = rgb_img.shape[:2]
            x1, y1, x2, y2 = map(int, box_xyxy)
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h, y2))
            if x1 >= x2 or y1 >= y2:
                return None
            full_mask = np.zeros((h, w), dtype=np.float32)
            full_mask[y1:y2, x1:x2] = 1.0
            return full_mask

        # 检查 FastSAM 模型是否已初始化
        if self.fastsam_model is None:
            raise RuntimeError("FastSAM 模型未初始化，请先调用 reset()。")

        # 确保输入检测框坐标合法，并在图像范围内裁剪，避免 FastSAM 处理异常框导致错误
        h, w = rgb_img.shape[:2]
        x1, y1, x2, y2 = map(int, box_xyxy)
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        if x1 >= x2 or y1 >= y2:
            return None

        # 只将检测框内区域送入 FastSAM
        crop_img = rgb_img[y1:y2, x1:x2]
        if crop_img.size == 0:
            return None

        local_box = np.array([0, 0, crop_img.shape[1], crop_img.shape[0]], dtype=np.float32)

        predict_kwargs = {
            'bboxes': [local_box.tolist()],
            'conf': self.args.fastsam_conf,  # FastSAM prompt 推理置信度阈值
            'device': self.args.fastsam_device,
            'verbose': False,
        }
        if det_label:
            # 部分 FastSAM 版本不支持 labels 参数，兼容处理
            predict_kwargs['labels'] = [str(det_label)]

        # 调用 FastSAM 进行分割，获取候选掩码列表
        try:
            results = self.fastsam_model.predict(crop_img, **predict_kwargs)
        except TypeError as e:
            if 'labels' in predict_kwargs and 'unexpected keyword argument' in str(e):
                predict_kwargs.pop('labels', None)
                results = self.fastsam_model.predict(crop_img, **predict_kwargs)
            else:
                raise

        if not results:
            return None

        # 从 FastSAM 返回的候选掩码中选择与输入检测框重叠度最高的一个作为最终掩码
        result = results[0]
        if getattr(result, "masks", None) is None or getattr(result.masks, "data", None) is None:
            return None

        # 处理 FastSAM 返回的掩码数据，确保形状正确，并与输入图像尺寸匹配
        masks = result.masks.data
        if torch.is_tensor(masks):
            masks = masks.detach().cpu().numpy()
        if masks.ndim == 2:
            masks = masks[None, ...]
        if masks.shape[0] == 0:
            return None

        # 如果 FastSAM 返回了多个候选掩码，计算每个掩码与输入检测框的 IoU，选择 IoU 最高的掩码作为最终结果
        candidate_boxes = None
        if getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
            candidate_boxes = result.boxes.xyxy.detach().cpu().numpy()
            if len(candidate_boxes) != masks.shape[0]:
                candidate_boxes = None

        # 计算每个候选掩码与局部框的 IoU，选择 IoU 最高的掩码作为最终结果
        prompt_box = local_box
        best_idx = None
        best_score = -1.0
        for idx, mask in enumerate(masks):
            mask_np = mask > 0.5
            candidate_box = None
            if candidate_boxes is not None:
                candidate_box = candidate_boxes[idx]
            else:
                candidate_box = self._mask_to_bbox(mask_np)
            if candidate_box is None:
                continue
            score = self._bbox_iou(prompt_box, candidate_box)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            return None

        # 返回与输入检测框重叠度最高的掩码，并贴回到全图坐标
        selected_mask = masks[best_idx] > 0.5
        if selected_mask.shape != crop_img.shape[:2]:
            selected_mask = cv2.resize(
                selected_mask.astype(np.uint8),
                (crop_img.shape[1], crop_img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        full_mask = np.zeros((h, w), dtype=np.float32)
        full_mask[y1:y2, x1:x2] = selected_mask.astype(np.float32)
        return full_mask

    def _get_prompt_channel(self, label_name):
        """
        功能：在 prompt_list 中查找给定 label 对应的语义通道索引（相对偏移）。  
        输入：label_name — 字符串   
        输出：对应类别整数索引
        """
        target = self.mask2former_label_alias.get(label_name, label_name)
        for idx, prompt in enumerate(self.prompt_list):
            norm = self.mask2former_label_alias.get(prompt, prompt)
            if norm == target:
                return idx
        return None

    def _resolve_sofa_chair_conflict(self, map_pred, old_map):
        '''
        功能: 基于连通域交并比(IoU)解决 sofa 与 chair 的语义冲突。

        规则1 (逐实例): 新 sofa 每个连通域（≈单个检测实例投影）独立与旧 chair 判断，
                   若与任一旧 chair 连通域的 IoU > IOU_THR 或被旧 chair 覆盖 >60%，
                   则仅废弃该 sofa 实例的观测，不影响其他 sofa 实例。
        规则2 (逐实例): 新 chair 每个连通域独立与旧 sofa 判断，
                   若与某块旧 sofa 连通域的 IoU > IOU_THR，
                   则清除该整块旧 sofa 连通域。
        规则3: 被 chair 边界包围的 sofa 连通域 → 清零。

        输入：map_pred(更新后的全局地图)，old_map(更新前的旧地图)
        输出：（直接修改）
        '''
        IOU_THR = 0.3

        sofa_idx = self._get_prompt_channel('couch')
        chair_idx = self._get_prompt_channel('chair')
        if sofa_idx is None or chair_idx is None:
            return

        sofa_ch = 4 + sofa_idx
        chair_ch = 4 + chair_idx

        # ---- 提取通道并转 numpy ----
        old_sofa = old_map[0, sofa_ch].detach().cpu().numpy()
        old_chair = old_map[0, chair_ch].detach().cpu().numpy()
        new_sofa = map_pred[0, sofa_ch].detach().cpu().numpy()
        new_chair = map_pred[0, chair_ch].detach().cpu().numpy()

        # ---- 当前观测在 sofa/chair 通道上的增量区域 ----
        sofa_inc = (new_sofa > old_sofa + 0.01)
        chair_inc = (new_chair > old_chair + 0.01)

        # ---- 旧地图上已确认的 chair/sofa 区域 ----
        old_chair_high = (old_chair >= 0.5)
        old_sofa_high = (old_sofa > 0)  # 所有 sofa 区域，不设置信度过滤

        sofa_upd = old_sofa.copy()

        # ================================================================
        #  Rule 1 (逐连通域): 每个新 sofa 连通域独立与旧 chair 判断
        # ================================================================
        if sofa_inc.any():
            if not old_chair_high.any():
                # 没有旧 chair → 全盘接受新 sofa
                sofa_upd[sofa_inc] = new_sofa[sofa_inc]
            else:
                sofa_inc_labels = skimage.measure.label(sofa_inc, connectivity=2)
                # 预标记旧 chair 连通域（复用）
                chair_labels = skimage.measure.label(old_chair_high, connectivity=2)
                for region in skimage.measure.regionprops(sofa_inc_labels):
                    comp = (sofa_inc_labels == region.label)
                    # 条件 A: 该 sofa 连通域与任一旧 chair 连通域的最佳 IoU
                    best_iou = 0.0
                    for chair_region in skimage.measure.regionprops(chair_labels):
                        chair_comp = (chair_labels == chair_region.label)
                        overlap = (comp & chair_comp).sum()
                        union = (comp | chair_comp).sum()
                        if union < 1:
                            continue
                        iou = overlap / union
                        best_iou = max(best_iou, iou)
                    # 条件 B: 该 sofa 像素中落在旧 chair 上的比例
                    on_chair_ratio = (comp & old_chair_high).sum() / comp.sum()
                    if not (best_iou > IOU_THR or on_chair_ratio > 0.6):
                        # 无冲突 → 写入该 sofa 实例观测
                        sofa_upd[comp] = new_sofa[comp]
                    # 有冲突 → 保留旧值（sofa_upd 初始为 old_sofa，无需额外操作）

        # ================================================================
        #  Rule 2 (逐连通域): 每个新 chair 连通域独立与旧 sofa 判断
        # ================================================================
        chair_high_inc = chair_inc & (new_chair > 0.4)
        if chair_high_inc.any():
            # 新 chair 位置无条件清理 sofa（chair 语义优先于 sofa）
            sofa_upd[chair_high_inc] = 0.0
            if old_sofa_high.any():
                chair_inc_labels = skimage.measure.label(chair_high_inc, connectivity=2)
                old_sofa_labels = skimage.measure.label(old_sofa_high, connectivity=2)
                for region in skimage.measure.regionprops(chair_inc_labels):
                    comp = (chair_inc_labels == region.label)
                    # 检查该 chair 连通域与每块旧 sofa 连通域的 IoU
                    for sofa_region in skimage.measure.regionprops(old_sofa_labels):
                        sofa_comp = (old_sofa_labels == sofa_region.label)
                        overlap = (comp & sofa_comp).sum()
                        union = (comp | sofa_comp).sum()
                        if union < 1:
                            continue
                        if overlap / union > IOU_THR:
                            # 该 chair 实例严重覆盖旧 sofa → 清除整块旧 sofa
                            sofa_upd[sofa_comp] = 0.0

        # ================================================================
        #  Rule 3: 被 chair 边界包围的 sofa 连通域 → 清零
        # ================================================================
        cur_chair = map_pred[0, chair_ch].detach().cpu().numpy()
        chair_binary = (cur_chair >= 0.5)

        sofa_labels = skimage.measure.label(sofa_upd, connectivity=2)
        for region in skimage.measure.regionprops(sofa_labels):
            comp = (sofa_labels == region.label)
            if comp.sum() < 10:          # 跳过微小噪点
                continue
            dilated = skimage.morphology.dilation(comp, skimage.morphology.square(3))
            boundary = dilated & (~comp)
            if boundary.sum() < 1:
                continue
            chair_on_boundary = (boundary & chair_binary).sum()
            surround_ratio = chair_on_boundary / boundary.sum()
            if surround_ratio > 0.8: #附近80%都是chair
                sofa_upd[comp] = 0.0

        map_pred[0, sofa_ch] = torch.from_numpy(sofa_upd).to(map_pred.device)

    def update(self, obs, agent_state, detections, eve_angle=0.0):
        '''
        功能: 根据当前观测和位姿更新全局地图
        输入: obs - 当前 RGBD + 真值语义，agent_state - 当前智能体位姿，detections - 当前检测结果列表
             eve_angle - 俯仰角，用于与导航模块保持一致
        输出: 无，更新 self.global_map 和 self.global_pose
        '''

        if self.init_pose is None: # 记录初始位姿
            self.init_pose = agent_state.position

        rel_pose_change = self._get_relative_pose(agent_state) # 计算相对位姿变化
        pose_tensor = torch.tensor([rel_pose_change], dtype=torch.float32).to(self.device) # 目的：将相对位姿变化转换为张量，形状 (1, 3)，并移动到模型所在设备

        # 深度图像预处理
        depth = obs['depth_sensor'].copy()
        if depth.ndim == 3:
            depth = depth.squeeze(2)
        h, w = depth.shape

        depth_clean = depth.copy()

        # ================================================================
        # 深度预处理 — 复刻 L3MVN 原版 _preprocess_depth
        # Habitat 深度格式: normalized [0,1], min_depth=0.5m, max_depth=5.0m
        # 参考: L3MVN-main/agents/sem_exp.py:425-440
        # ================================================================
        min_d = self.args.depth_min   # 0.5m
        max_d = self.args.depth_max   # 5.0m

        # 1) 逐列零值填充: depth=0 表示无效(无几何)，用该列最大有效值填充
        for i in range(depth_clean.shape[1]):
            col = depth_clean[:, i]
            col[col == 0.] = col.max()

        # 2) 裁剪远端: 接近最大距离(>0.99)的像素不可靠，标记为0
        depth_clean[depth_clean > 0.999] = 0.
        # 3) 剩余零值(真正无效的)设为哨兵值，投影后会超出体素网格被丢弃
        depth_clean[depth_clean == 0] = 100.0
        # 4) 转为厘米: depth_cm = min_d*100 + depth_norm * (max_d-min_d)*100
        depth_clean = min_d * 100.0 + depth_clean * (max_d - min_d) * 100.0

        # 5) 生成语义掩码 - 使用 FastSAM 进行精确分割
        rgb_img = obs.get('color_sensor', obs.get('rgb'))
        if rgb_img is None:
            raise KeyError("obs 中缺少 color_sensor / rgb，无法使用 FastSAM 分割。")

        sem_seg = None
        if self.use_mask2former:
            sem_seg = self._get_mask2former_sem_seg(rgb_img)

        semantic_mask = np.zeros((h, w, self.num_prompts), dtype=np.float32) # 初始化语义掩码，每个通道对应一个提示词类别

        # ---- 预收集所有 sofa/chair 检测框，用于 image-space IoU 冲突检测 ----
        # （仅在 resolve_sofa_chair_conflict 启用时）
        if self.resolve_sofa_chair_conflict:
            sofa_label_candidates = {'couch', 'sofa'}
            chair_label_candidates = {'chair'}
            sofa_boxes = []   # [(x1,y1,x2,y2), ...]  ← 当前未使用，为后续增强预留
            chair_boxes = []  # [(x1,y1,x2,y2), ...]
            for det in detections:
                label = det.get('label', '')
                if label in sofa_label_candidates:
                    sofa_boxes.append(det['box'])
                elif label in chair_label_candidates:
                    chair_boxes.append(det['box'])

        # 遍历检测结果列表，对每个检测框使用 FastSAM 进行分割，并将分割掩码叠加到对应的语义通道中
        for det in detections:
            class_idx = det['id']  # 检测框对应的类别索引
            if class_idx < 0 or class_idx >= self.num_prompts:
                continue

            det_score = float(np.clip(det.get('score', 1.0), 0.0, 1.0)) # 检测框的置信度，默认为 1.0，如果提供了 score 字段则使用，并确保在 [0, 1] 范围内
            if det_score <= 0.0:
                continue

            x1, y1, x2, y2 = map(int, det['box'])  # 转为整数像素坐标
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h, y2))
            if x1 >= x2 or y1 >= y2:
                continue

            prompt_mask = None
            if self.use_mask2former and sem_seg is not None:
                prompt_mask = self._get_mask2former_mask(
                    sem_seg,
                    np.array([x1, y1, x2, y2], dtype=np.float32),
                    det.get('label', ''),
                )
            if prompt_mask is None:
                # 将清洗后的框作为 FastSAM prompt，获取物体精确像素掩码
                prompt_mask = self._predict_fastsam_mask(
                    rgb_img,
                    np.array([x1, y1, x2, y2], dtype=np.float32),
                    det.get('label', ''),
                )
            if prompt_mask is None:
                continue

            # ── 有效深度覆盖率检查：bbox 内有效深度像素占比过低时丢弃，避免远端噪声投影 ──
            valid_depth = (depth_clean >= min_d * 100.0) & (depth_clean <= max_d * 100.0)
            total_px = (x2 - x1) * (y2 - y1)  # 始终使用 bbox 面积作为分母
            valid_px = int(np.sum(valid_depth[y1:y2, x1:x2]))
            depth_ratio = valid_px / total_px if total_px > 0 else 0.0
            if depth_ratio < self.min_valid_depth_ratio:
                continue  # 有效深度占比不足，跳过该检测框

            # 深度分位数裁剪：剔除掩码内极端深度离群点，避免拖尾
            if self.use_mask_depth_quantile:
                    depth_mask = prompt_mask > 0.5
                    valid_depth_q = (depth_clean >= min_d * 100.0) & (depth_clean <= max_d * 100.0)
                    depth_samples = depth_clean[depth_mask & valid_depth_q]
                    if depth_samples.size >= self.mask_depth_min_pixels:
                        q_low = np.quantile(depth_samples, self.mask_depth_quantile_low)
                        q_high = np.quantile(depth_samples, self.mask_depth_quantile_high)
                        depth_consistent = (depth_clean >= q_low) & (depth_clean <= q_high)
                        prompt_mask = prompt_mask * depth_consistent.astype(np.float32)

            # 按检测置信度加权融合，避免低置信度（如 VLM 拒绝后的 0.3）被当作满置信度写图
            weighted_mask = prompt_mask * det_score

            # 将分割掩码叠加到当前类别通道（允许多个检测结果在同一通道叠加）
            semantic_mask[:, :, class_idx] = np.maximum(semantic_mask[:, :, class_idx], weighted_mask)

        # 构造 L3MVN 原版输入: [rgb(3ch), depth_cm(1ch), semantic(N ch)]
        dummy_rgb = np.zeros((h, w, 3), dtype=np.float32)  # 占位 RGB（L3MVN 实际不用）
        state = np.concatenate((dummy_rgb, np.expand_dims(depth_clean, 2), semantic_mask), axis=2)
        state_tensor = torch.from_numpy(state).permute(2, 0, 1).unsqueeze(0).to(self.device)

        eve_angle_np = np.array([eve_angle], dtype=np.float32)

        with torch.no_grad():
            # L3MVN 原版返回 3 个值: translated, map_pred, current_poses
            # 保存旧地图快照，用于更新后解决 sofa/chair 语义冲突
            old_map_before = self.global_map.clone() if (self.prompt_list and self.resolve_sofa_chair_conflict) else None
            _, map_pred, current_poses = self.mapper(
                state_tensor, pose_tensor, self.global_map, self.global_pose, eve_angle_np
            )
            # 语义冲突后处理：解决 sofa 误覆盖 chair 的问题
            if old_map_before is not None and map_pred.shape[1] > 4:
                self._resolve_sofa_chair_conflict(map_pred, old_map_before)
            self.global_map = map_pred  # 更新全局地图
            self.global_pose = current_poses  # 更新全局位姿

        # 提取供外部使用的栅格地图: [obstacle, explored, wall, sem_0, sem_1, ...]
        # L3MVN 地图通道: [0]=obstacle, [1]=explored, [2]=wall, [3]=past_locs, [4:]=semantic
        full_map = self.global_map.squeeze(0).cpu().numpy()
        obstacle = full_map[0]      # channel 0: obstacle
        explored = full_map[1]      # channel 1: explored
        wall = full_map[2]          # channel 2: wall
        semantic = full_map[4:] if full_map.shape[0] > 4 else np.zeros((0, self.map_dim, self.map_dim), dtype=np.float32)  # channel 4+: semantic categories

        self.grid_map = np.concatenate(
            [obstacle[np.newaxis, ...], explored[np.newaxis, ...], wall[np.newaxis, ...], semantic],
            axis=0,
        ).astype(np.float32)

        # ----- 标记智能体脚下的可通行圆形区域 -----
        try:
            # global_pose 是 tensor [1,3]，前两项单位为米 (x, y)
            cp = self.global_pose[0].cpu().numpy()
            # 将世界坐标(m)转换为栅格坐标 (row, col)
            agent_c = int(np.clip(cp[0] * 100.0 / self.map_resolution, 0, self.map_dim - 1))
            agent_r = int(np.clip(cp[1] * 100.0 / self.map_resolution, 0, self.map_dim - 1))

            # 半径 0.18 m -> 18 cm，resolution 单位为 cm/pixel
            radius_cm = 18.0
            radius_px = max(1, int(radius_cm / float(self.map_resolution)))

            rr = np.arange(0, self.map_dim)[:, None]
            cc = np.arange(0, self.map_dim)[None, :]
            mask = (rr - agent_r) ** 2 + (cc - agent_c) ** 2 <= (radius_px ** 2)

            # 将该区域标记为已探索且清除障碍物标记
            self.grid_map[1][mask] = 1.0  # explored
            self.grid_map[0][mask] = 0.0  # obstacle
            self.grid_map[2][mask] = 0.0  # wall（脚底清除，保持与障碍物一致）
        except Exception:
            # 容错：若 global_pose 未初始化或转换失败，忽略该步骤
            pass

    def get_frontiers(self, min_cluster_size=None):
        """
        功能：提取前沿点 (explored-obstacle 边界，且不被障碍物遮挡)     
        输入: min_cluster_size - 前沿点聚类最小有效像素数，默认为 self.frontier_min_cluster_size    
        输出：前沿点的 (row, col) 坐标列表
        """
        if min_cluster_size is None:
            min_cluster_size = self.frontier_min_cluster_size

        if self.grid_map is None:
            return np.empty((0, 2), dtype=np.int32)

        explored = self.grid_map[1]  # explored 层
        obstacle = self.grid_map[0]  # obstacle 层

        # 闭运算填充障碍物内小空洞，避免空洞边缘产生虚假前沿
        obstacle_closed = skimage.morphology.closing(
            (obstacle > 0.5).astype(np.uint8),
            skimage.morphology.disk(3),
        ).astype(np.float32)

        dilated = skimage.morphology.dilation(explored, skimage.morphology.square(5))
        edge = np.clip(dilated - explored, 0.0, 1.0)  # explored-obstacle 边界
        obstacle_dilated = skimage.morphology.dilation(obstacle_closed, skimage.morphology.square(7))
        frontier_map = edge * (1 - obstacle_dilated)  # 去除被障碍物遮挡的边界
        frontier_binary = (frontier_map > 0.5).astype(np.uint8)

        # 连通分量过滤：去除像素数 < min_cluster_size 的孤立小片前沿
        labels = skimage.measure.label(frontier_binary, connectivity=2)
        filtered = np.zeros_like(frontier_binary)
        kept_regions = []
        for region in skimage.measure.regionprops(labels):
            if region.area >= min_cluster_size:
                filtered[labels == region.label] = 1
                kept_regions.append(region)

        # 每个连通前沿簇仅保留 1 个代表点（几何中心最近像素）
        representative_frontiers = []
        for region in kept_regions:
            coords = region.coords  # [N, 2], 每行是 (row, col)
            if coords.shape[0] == 0:
                continue
            centroid = np.array(region.centroid, dtype=np.float32)
            d2 = np.sum((coords.astype(np.float32) - centroid[None, :]) ** 2, axis=1)
            best_idx = int(np.argmin(d2))
            representative_frontiers.append(coords[best_idx])

        frontier_return_count = len(representative_frontiers)

        if frontier_return_count == 0:
            return np.empty((0, 2), dtype=np.int32)
        return np.asarray(representative_frontiers, dtype=np.int32)
