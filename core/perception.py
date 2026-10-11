# core/perception.py
import os
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from ultralytics import YOLOWorld
from utils.llm_client import LLMClient
from utils.vlm_client import VLMClient
from typing import Optional, List, Dict


class PerceptionModule:
    """感知模块 (语义建图模块部分)：根据目标类别设置提示词，并使用 YOLO-World 或 YOLO11 进行检测。"""
    def __init__(self, config, llm_api_key: str, llm_base_url: str = "https://api.deepseek.com", llm_model: str = "deepseek-reasoner",
                 vlm_api_key: Optional[str] = None, vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1", vlm_model: str = "qwen3.7-plus"):
        '''初始化 LLM 客户端、VLM 客户端。检测模型采用懒加载，在 set_prompts 时按需加载。'''
        self.cfg = config
        mapping_cfg = config.get('mapping', {})
        self.detection_conf = mapping_cfg.get('detection_conf_threshold', 0.3)
        self.detection_iou = mapping_cfg.get('detection_iou_threshold', 0.45)
        self.vlm_clean_min_conf = mapping_cfg.get('vlm_clean_min_conf', 0.3)
        self.vlm_clean_max_conf = mapping_cfg.get('vlm_clean_max_conf', 0.75)
        self.classes = []
        self.positive_classes = []
        self.negative_classes = []

        # 读取模型选择策略：auto / yolo11 / yoloworld
        self.model_selection = mapping_cfg.get('model_selection', 'auto')
        # 懒加载：模型引用，首次 set_prompts 时按需加载
        self._yolo11_model = None
        self._yoloworld_model = None
        self.model = None          # 当前激活的检测模型
        self.use_yolo11 = None     # 当前 episode 使用的检测器类型（由 set_prompts 决定）
        self.coco_to_prompt_map: Optional[Dict[int, tuple]] = None

        # 初始化 LLM 客户端
        print(f"[Perception] 初始化 LLM 客户端 ({llm_model})...")
        llm_client_cfg = {
            **config.get('mapping', {}),
            **config.get('llm', {})
        }
        self.llm_client = LLMClient(
            llm_client_cfg,
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=llm_model
        )
        
        # 初始化 VLM 客户端（可选）
        if vlm_api_key:
            print(f"[Perception] 初始化 VLM 客户端 ({vlm_model})，用于检测结果清洗...")
            self.vlm_client = VLMClient(
                api_key=vlm_api_key,
                base_url=vlm_base_url,
                model=vlm_model,
                show_reasoning=mapping_cfg.get('vlm_show_reasoning', False),
            )
            self.use_vlm = True
        else:
            print("[Perception] 未配置 VLM API Key，跳过 VLM 清洗步骤")
            self.vlm_client = None
            self.use_vlm = False

        # 目标物体类别（由 set_prompts 设置）
        self.goal_category = None
        # 开关：true 则 VLM 只验证目标物体
        self.vlm_only_goal_object = mapping_cfg.get('vlm_only_goal_object', False)

    @staticmethod
    def _bayesian_fusion(p1: float, p2: float) -> float:
        """
        功能：贝叶斯融合两个独立观测的概率（对数几率形式），假设均匀先验。
        公式: posterior = (p1*p2) / (p1*p2 + (1-p1)*(1-p2))
        等价于: logit(posterior) = logit(p1) + logit(p2)    

        输入：p1-第1个概率值 ,p2-第2个概率值    

        输出：融合后的概率
        """
        import numpy as np
        eps = 1e-6
        p1 = np.clip(p1, eps, 1 - eps)
        p2 = np.clip(p2, eps, 1 - eps)
        # logit(p) = ln(p / (1-p))
        # posterior = sigmoid(logit(p1) + logit(p2))
        logit_sum = np.log(p1 / (1 - p1)) + np.log(p2 / (1 - p2))
        posterior = 1.0 / (1.0 + np.exp(-logit_sum))
        return float(posterior)

            

    def set_prompts(self, goal_category):
        """
        [论文 3.3] 动态选择检测器类型（YOLO11 闭集 / YOLO-World 开放词汇），
        调用 LLM 生成 Prompt 列表。

        功能：模型选择策略 (model_selection)：
          auto    → 若目标类别属于 COCO 80 类或 HM3D 6 类，使用 YOLO11 + COCO 过滤
          yolo11  → 强制 YOLO11 闭集检测
          yoloworld → 强制 YOLO-World 开放词汇检测      
        输入：goal_category-目标类别名称    
        输出：list-合并后的提示词列表
        """
        # 保存目标类别（供 VLM 开关使用）
        self.goal_category = goal_category

        # ── 1) 决定检测器类型 ──
        if self.model_selection == 'yolo11':
            use_yolo11 = True
        elif self.model_selection == 'yoloworld':
            use_yolo11 = False
        else:  # 'auto' — 根据目标类别自动判断
            from utils.coco_labels import is_coco_category
            use_yolo11 = is_coco_category(goal_category)

        self.use_yolo11 = use_yolo11

        # ── 2) 懒加载检测模型 ──
        mapping_cfg = self.cfg.get('mapping', {})
        if use_yolo11:
            if self._yolo11_model is None:
                yolo11_weights = mapping_cfg.get('yolo11_weights', 'yolo11x.pt')
                print(f"[Perception] 首次使用 YOLO11，加载权重 {yolo11_weights}...")
                from ultralytics import YOLO
                self._yolo11_model = YOLO(yolo11_weights)
            self.model = self._yolo11_model
        else:
            if self._yoloworld_model is None:
                yolo_weights = mapping_cfg.get('yolo_world_weights', 'yolov8s-worldv2.pt')
                print(f"[Perception] 首次使用 YOLO-World，加载权重 {yolo_weights}...")
                self._yoloworld_model = YOLOWorld(yolo_weights)
                # [batch复用] 立即移到 GPU，确保 set_classes 时 CLIP 建在正确设备上
                if torch.cuda.is_available():
                    self._yoloworld_model.to('cuda')
            self.model = self._yoloworld_model

        # ── 3) 调用 LLM 生成提示词 ──
        generator_type = "YOLO11 (闭集)" if use_yolo11 else "YOLO-World (开放词汇)"
        print(f"[Perception] 调用 LLM 生成'{goal_category}'的提示词 [检测器={generator_type}]...")
        pos, neg = self.llm_client.generate_prompts(goal_category, coco_only=use_yolo11)

        self.positive_classes = pos
        self.negative_classes = neg
        self.classes = pos + neg

        # ── 4) 设置检测器 ──
        if use_yolo11:
            # YOLO11：建立 COCO 80 类 → prompt 索引的映射
            from utils.coco_labels import build_coco_to_prompt_mapping
            self.coco_to_prompt_map = build_coco_to_prompt_mapping(self.classes)
            matched = len(self.coco_to_prompt_map)
            total_prompts = len(self.classes)
            print(f"[Perception] YOLO11 COCO→Prompt 映射已构建: {matched} 个 COCO 类匹配到 {total_prompts} 个提示词")
        else:
            # YOLO-World：设置开放词汇类别
            self.model.set_classes(self.classes)
            self.coco_to_prompt_map = None

        print(f"[Perception] {generator_type} 提示词 - 正向：{pos}, 负向：{neg}")
        return self.classes

    def detect_yoloworld(self, rgb_img, depth_img: Optional[np.ndarray] = None,
                         fov_deg: float = 90.0, img_w: int = 1280, img_h: int = 960) -> List[Dict]:
        """
        使用 YOLO-World 对输入的 RGB 图像进行开放词汇检测。
        输入：RGB 图像 (H, W, 3)，深度图 (可选)，相机参数
        输出：检测结果列表 (字典)，包含边界框、类别、ID、置信度
        """
        # YOLO-World 推理
        results = self.model.predict(rgb_img, conf=self.detection_conf, iou=self.detection_iou, augment=True, verbose=False)
        result = results[0].cpu()
        detections = []

        if not result.boxes:
            return detections

        # ---- VLM 并行化：两步走 ----
        # 第一步：收集所有框的信息，标记哪些需要 VLM 验证
        boxes_info = []
        for box in result.boxes:
            xyxy = box.xyxy[0].numpy().astype(int)
            conf = float(box.conf)
            cls_id = int(box.cls)
            label = self.classes[cls_id]

            need_vlm = (
                self.use_vlm
                and self.vlm_clean_min_conf <= conf <= self.vlm_clean_max_conf
                and (not self.vlm_only_goal_object or (self.goal_category and label == self.goal_category))
            )
            boxes_info.append(dict(xyxy=xyxy, conf=conf, cls_id=cls_id, label=label, need_vlm=need_vlm))

        # 第二步：并行发起 VLM 请求
        vlm_targets = [(i, b) for i, b in enumerate(boxes_info) if b['need_vlm']]
        if vlm_targets:
            with ThreadPoolExecutor(max_workers=8) as executor:
                fut_map = {}
                for idx, b in vlm_targets:
                    fut = executor.submit(self.vlm_client.verify_detection, rgb_img, b['xyxy'], b['label'], b['conf'])
                    fut_map[fut] = idx
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    vlm_prob = fut.result()
                    boxes_info[idx]['conf'] = self._bayesian_fusion(boxes_info[idx]['conf'], vlm_prob)

        # 第三步：组装结果
        for b in boxes_info:
            detections.append(dict(box=b['xyxy'], label=b['label'], id=b['cls_id'], score=b['conf']))
        return detections

    def detect_yolo11(self, rgb_img, depth_img: Optional[np.ndarray] = None,
                      fov_deg: float = 90.0, img_w: int = 1280, img_h: int = 960) -> List[Dict]:
        """
        功能：使用 YOLO11 对输入的 RGB 图像进行 COCO 80 类闭集检测。
        检测结果通过 coco_to_prompt_map 映射，将 COCO 类别索引转换为
        prompt_list 中的索引位置，以兼容上游语义地图的通道索引约定。    

        输入：RGB 图像 (H, W, 3)，深度图 (可选)，相机参数    
        输出：检测结果列表 (字典)，包含边界框、类别、ID (prompt 索引)、置信度
        """
        results = self.model.predict(rgb_img, conf=self.detection_conf, iou=self.detection_iou, augment=True, verbose=False)
        result = results[0].cpu()
        detections = []

        if result.boxes is None:
            return detections

        # ---- VLM 并行化：两步走 ----
        # 第一步：收集所有框的信息，标记哪些需要 VLM 验证
        boxes_info = []
        for box in result.boxes:
            xyxy = box.xyxy[0].numpy().astype(int)
            conf = float(box.conf)
            coco_cls_id = int(box.cls)

            mapped = self.coco_to_prompt_map.get(coco_cls_id)
            if mapped is None:
                continue
            prompt_idx, prompt_label = mapped

            need_vlm = (
                self.use_vlm
                and self.vlm_clean_min_conf <= conf <= self.vlm_clean_max_conf
                and (not self.vlm_only_goal_object or (self.goal_category and prompt_label == self.goal_category))
            )
            boxes_info.append(dict(xyxy=xyxy, conf=conf, prompt_idx=prompt_idx,
                                   prompt_label=prompt_label, coco_cls_id=coco_cls_id, need_vlm=need_vlm))

        # 第二步：并行发起 VLM 请求
        vlm_targets = [(i, b) for i, b in enumerate(boxes_info) if b['need_vlm']]
        if vlm_targets:
            with ThreadPoolExecutor(max_workers=8) as executor:
                fut_map = {}
                for idx, b in vlm_targets:
                    fut = executor.submit(self.vlm_client.verify_detection, rgb_img, b['xyxy'], b['prompt_label'], b['conf'],
                                          depth_img=depth_img, fov_deg=fov_deg, img_w=img_w, img_h=img_h)
                    fut_map[fut] = idx
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    vlm_prob = fut.result()
                    boxes_info[idx]['conf'] = self._bayesian_fusion(boxes_info[idx]['conf'], vlm_prob)

        # 第三步：组装结果
        for b in boxes_info:
            detections.append(dict(box=b['xyxy'], label=b['prompt_label'], id=b['prompt_idx'],
                                   score=b['conf'], coco_cls_id=b['coco_cls_id']))
        return detections

    def detect(self, rgb_img, depth_img: Optional[np.ndarray] = None,
              fov_deg: float = 90.0, img_w: int = 1280, img_h: int = 960) -> List[Dict]:
        """
        检测调度入口：根据 use_yolo11 自动选择检测后端。
        输入：RGB 图像 (H, W, 3)
        输出：检测结果列表
        """
        if self.use_yolo11:
            return self.detect_yolo11(rgb_img, depth_img=depth_img, fov_deg=fov_deg, img_w=img_w, img_h=img_h)
        else:
            return self.detect_yoloworld(rgb_img, depth_img=depth_img, fov_deg=fov_deg, img_w=img_w, img_h=img_h)
