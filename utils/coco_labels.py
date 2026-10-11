"""
utils/coco_labels.py

COCO 80-class label definitions and mapping utilities for YOLO11 integration.

根据论文 3.3 节，当使用 YOLO11（闭集检测器）时，需要将 COCO 的 80 个预定义类别
动态映射到 LLM 生成的正/负向提示词索引上，以便将检测结果写入正确的语义地图通道。
"""

# COCO 80 类列表（与 ultralytics YOLO11 内置类别一致，索引 0-79）
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]

# 别名映射：将 COCO / 提示词中的命名变体归一化
# 仅保留 HM3D ObjectNav 6 个目标类别相关的别名，其余已移除。
# 格式：{变体名称: 规范名称}  规范名称必须与 COCO_CLASSES 中拼写一致。
ALIAS_MAP = {
    # ── sofa → couch ──
    'sofa': 'couch',
    'couch': 'couch',
    'sofa_chair': 'couch',
    # ── tv_monitor → tv ──
    'tv': 'tv',
    'television': 'tv',
    'tv_monitor': 'tv',
    'monitor': 'tv',
    'display': 'tv',
    'screen': 'tv',
    # ── plant → potted plant ──
    'potted plant': 'potted plant',
    'potted_plant': 'potted plant',
    'plant': 'potted plant',
    'potted': 'potted plant',
    # ── toilet ──
    'toilet': 'toilet',
    'toilet bowl': 'toilet',
    'toilet_seat': 'toilet',
    # ── bed ──
    'bed': 'bed',
    'bed_': 'bed',
    # ── chair ──
    'chair': 'chair',
    'armchair': 'chair',
}


def normalize_label(label: str) -> str:
    """
    功能：归一化标签：去除首尾空格、转小写、将连字符和下划线替换为空格。    
    最终统一用单个空格分隔，方便后续精确匹配和模糊匹配。
    """
    if not isinstance(label, str):
        return ''
    normalized = label.strip().lower()
    normalized = normalized.replace('-', ' ').replace('_', ' ')
    # 将多个连续空格压缩为单个空格
    parts = normalized.split()
    return ' '.join(parts)


# 对 ALIAS_MAP 的键做一次归一化，确保带下划线/连字符的键名也能正常匹配
NORMALIZED_ALIAS_MAP = {normalize_label(k): v for k, v in ALIAS_MAP.items()}


def find_prompt_match(coco_label: str, prompt_list: list) -> int:
    """
    功能：将单个 COCO 标签与 prompt_list 中的提示词进行匹配。   
    匹配优先级：
        1. 归一化后精确相等
        2. 通过 ALIAS_MAP 查表匹配
        3. 一方完全包含另一方（子串匹配，长度 >= 4）    
    输入：COCO标签，提示词列表

    输出：匹配到的 prompt 索引，未匹配返回 -1。
    """
    coco_norm = normalize_label(coco_label)
    if not coco_norm:
        return -1

    for i, prompt in enumerate(prompt_list):
        prompt_norm = normalize_label(prompt)
        if not prompt_norm:
            continue

        # 1) 精确匹配
        if coco_norm == prompt_norm:
            return i

        # 2) 别名匹配（查表映射到规范名）
        coco_canonical = NORMALIZED_ALIAS_MAP.get(coco_norm, coco_norm)
        prompt_canonical = NORMALIZED_ALIAS_MAP.get(prompt_norm, prompt_norm)
        if coco_canonical == prompt_canonical:
            return i

        # 3) 子串匹配（防止单字母误匹配，要求长度 >= 4）（不存在列表中的例外匹配）
        if len(coco_norm) >= 4 and len(prompt_norm) >= 4:
            if coco_norm in prompt_norm or prompt_norm in coco_norm:
                return i

    return -1


def is_coco_category(category: str) -> bool:
    """
    功能：检查给定类别名称是否属于 COCO 80 类之一（支持别名匹配）。
    用于动态判断是否使用 YOLO11（闭集检测器）。     
    输入：category-类别名称     
    输出：bool-是返回True；否返回False
    """
    return find_prompt_match(category, COCO_CLASSES) >= 0


def build_coco_to_prompt_mapping(prompt_list: list, coco_classes=None):
    """
    构建 COCO 索引 → (prompt_index, prompt_name) 的静态映射字典。

    输入：
    ----------
    prompt_list : list[str]
        LLM 生成的所有提示词（正向 + 负向），顺序与语义地图通道一致。
    coco_classes : list[str] or None
        COCO 标签列表，默认使用 COCO_CLASSES (80 类)。

    输出：
    -------
    dict[int, tuple[int, str]] 
        {coco索引: (提示词索引, 提示词类别名)}
    """
    if coco_classes is None:
        coco_classes = COCO_CLASSES

    mapping = {}
    for coco_idx, coco_label in enumerate(coco_classes):
        prompt_idx = find_prompt_match(coco_label, prompt_list)
        if prompt_idx >= 0:
            mapping[coco_idx] = (prompt_idx, prompt_list[prompt_idx])
    return mapping
