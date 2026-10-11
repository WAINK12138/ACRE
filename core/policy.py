import math
import numpy as np
import cv2
from collections import deque
from utils.llm_client import LLMClient
from typing import List, Dict, Optional, Tuple


class SemanticPolicyModule:
    """
    语义策略模块（全局策略）：基于 LLM 推理和自适应权重选择最优前沿点。
    
    根据研究计划 3.4 节实现：
    1. 若地图上有目标类别，导航到最近可达点
    2. 若无目标，遍历前沿点，获取语义上下文
    3. LLM 推理目标出现概率 + 负向排斥得分
    4. 综合信息增益、移动成本、自适应权重
    5. 选择得分最高的前沿点
    """
    
    # 正向语义关联打分提示词（已合并为一段话，含占位符，直接发给 reasoner）
    POSITIVE_SCORING_PROMPT = (
        "你是一个部署在室内实体机器人上的高级全局导航策略大脑。\n"
        "当前任务：评估未知环境中，局部前沿点（Frontier）周围存在的已知物体，对寻找最终目标的【正向语义引导价值】。\n\n"
        "【当前状态】\n"
        "最终导航目标：【{goal_category}】\n"
        "前沿点附近已确认物体（3米内）：【{object_name}】\n\n"
        "【评分任务】\n"
        "请基于人类室内空间布局常识，评估：发现【{object_name}】是否暗示着【{goal_category}】极大概率就在这附近？\n"
        "请仅评估纯粹的常识相关性（无需考虑视觉误差），并给出一个 [0.0, 1.0] 之间的连续得分。请严格参考以下标尺：\n"
        "- 0.85 ~ 1.00 (强绑定)：两者通常紧密相连，或者存在直接的“支撑/放置”关系（如 电视柜 预示 电视，书桌 预示 电脑）。\n"
        "- 0.60 ~ 0.84 (同功能区)：两者通常位于同一个特定房间或功能区内（如 沙发 预示 电视，床 预示 衣柜）。\n"
        "- 0.30 ~ 0.59 (弱相关/通用物)：两者可能在同一房间，但也可能不在。该物体是全屋通用物，指引价值低（如 门、墙、窗户、垃圾桶）。\n"
        "- 0.00 ~ 0.29 (几乎无关联)：两者通常分布在完全不同的功能房间（如 马桶 预示 餐桌）。\n\n"
        "【绝对格式约束】\n"
        "- 必须且只能输出严格的纯 JSON 格式，严禁包含任何 Markdown 标记（如 ```json）或额外文本。\n"
        "- 必须将逐步推理思考过程（Chain-of-Thought）放在 \"reasoning\" 字段，字数严格控制在 50 字以内。\n"
        "- 最终得分必须放在固定的 \"score\" 字段中。\n"
        "【输出模板】\n"
        "{{\n"
        "  \"reasoning\": \"简述两者在家庭中的空间共现关系...\",\n"
        "  \"score\": 0.80\n"
        "}}"
    )
    
    # 负向空间排斥打分提示词（已合并为一段话，含占位符，直接发给 reasoner）
    NEGATIVE_SCORING_PROMPT = (
        "你是一个部署在室内实体机器人上的高级全局导航策略大脑。\n"
        "当前任务：评估未知环境中，局部前沿点（Frontier）周围存在的已知物体，是否对寻找最终目标产生了【强烈的空间互斥/功能区排斥】。\n\n"
        "【当前状态】\n"
        "最终导航目标：【{goal_category}】\n"
        "前沿点附近已确认物体（3米内）：【{object_name}】\n\n"
        "【评分任务】\n"
        "请基于人类室内空间布局常识，评估：发现【{object_name}】是否意味着机器人大概率走错了房间，通向了死胡同或错误的功能区？\n"
        "请仅评估纯粹的功能区排斥常识（无需考虑视觉误差），并给出一个 [0.0, 1.0] 之间的连续惩罚得分。请严格参考以下惩罚标尺：\n"
        "- 0.85 ~ 1.00 (严重排斥/走错房间)：两者属于完全互斥的独立功能房间（例如找“床”却看到了“马桶/浴缸”，找“沙发”看到了“油烟机”）。代表必须立刻让机器人回头。\n"
        "- 0.60 ~ 0.84 (中度排斥/跨区域)：通常不在同一个具体区域，暗示方向可能偏离主目标区（例如找“床”看到了“餐桌”）。\n"
        "- 0.10 ~ 0.59 (弱排斥/轻微违和)：功能不完全一致，但也可能出现在开放式大平层或相邻区域内。\n"
        "- 0.00 ~ 0.09 (无排斥/安全或同源)：【绝对不扣分区间】。如果该物体是全屋通用的中立物体（如“门”、“墙”、“纸箱”），或者它本身就和目标在**同一个房间**（如找“床”看到了“衣柜”），它的排斥惩罚必须趋近于 0.0！\n\n"
        "【绝对格式约束】\n"
        "- 必须且只能输出严格的纯 JSON 格式，严禁包含任何 Markdown 标记（如 ```json）或额外文本。\n"
        "- 必须将逐步推理思考过程（Chain-of-Thought）放在 \"reasoning\" 字段，字数严格控制在 50 字以内。只需判断功能区冲突程度。\n"
        "- 最终排斥惩罚分必须放在固定的 \"score\" 字段中。\n"
        "【输出模板】\n"
        "{{\n"
        "  \"reasoning\": \"简述两者是否存在功能房间冲突...\",\n"
        "  \"score\": 0.90\n"
        "}}"
    )
    
    def __init__(self, config):
        self.cfg = config
        
        # LLM 客户端（用于语义推理）
        # 仅从 llm 段读取配置
        llm_cfg = config.get('llm', {})
        llm_api_key = llm_cfg.get('api_key', '')
        llm_base_url = llm_cfg.get('base_url', 'https://api.deepseek.com')
        llm_model = llm_cfg.get('model', 'deepseek-reasoner')

        if llm_api_key:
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
            self.use_llm = True
        else:
            self.llm_client = None
            self.use_llm = False
            print("[Policy] 未配置 LLM，使用纯几何探索策略")
        
        # 黑名单机制
        self.blacklist = []  # 前沿点黑名单
        self.goal_blacklist = []  # 目标点/保底点黑名单
        self.blacklist_radius_meter = config['policy'].get('blacklist_radius', 0.75)  # 米
        self.blacklist_clear_limit = config['policy'].get('blacklist_clear_limit', 3)  # 从配置文件读取
        self.blacklist_clear_count = 0
        self.blacklist_rotation_pending = False  # 所有前沿点都在黑名单中，请求主循环旋转一周
        self.exploration_complete = False
        
        # 语义地图参数（必须最先读取，后续参数依赖 map_resolution）
        self.map_resolution = config['mapping']['resolution']  # 0.05 m/pixel
        
        # 信息增益参数（配置文件输入为米，内部转为像素）
        information_gain_window_size_m = config['policy'].get('information_gain_window_size', 0.5)
        self.information_gain_window_size = int(information_gain_window_size_m / self.map_resolution)
        
        # 前沿点语义上下文半径
        self.perception_radius_m = config['policy'].get('frontier_context_radius_m', 3.0)  # 米
        self.perception_radius_grid = int(self.perception_radius_m / self.map_resolution)
        
        # 黑名单半径（栅格单位）
        self.blacklist_radius_grid = int(self.blacklist_radius_meter / self.map_resolution)

        # 【新增】目标到达判断阈值
        self.target_arrival_threshold_m = config['policy'].get('target_arrival_threshold', 0.1)  # 从配置文件读取，默认 0.1 米
        self.target_arrival_threshold_grid = int(self.target_arrival_threshold_m / self.map_resolution)
        
        # 【新增】目标检测概率阈值
        self.target_detection_threshold = config['policy'].get('target_detection_threshold', 0.65)
        self.target_min_connected_area = config['policy'].get('target_min_connected_area', 9)
        
        # 【新增】前沿点语义上下文收集的最低置信度阈值
        self.semantic_context_confidence_threshold = config['policy'].get('semantic_context_confidence_threshold', 0.65)
        self.positive_contribution_threshold = config['policy'].get('positive_contribution_threshold', 0.2)
        self.negative_penalty_threshold = config['policy'].get('negative_penalty_threshold', 0.4)

        # BFS盲区填充半径（米），转为像素，避免深度相机盲区缝隙导致BFS无法扩展
        blind_radius_m = config['policy'].get('blind_radius_m', 1.5)
        self.blind_radius_px = int(blind_radius_m / self.map_resolution)

        # BFS是否穿越墙体通道：false=闭运算堵死墙缝（原始行为BFS不能穿越），true=跳过闭运算保留墙缝
        self.bfs_cross_wall_passages = config['policy'].get('bfs_cross_wall_passages', False)

        self.debug_llm_scoring = config['policy'].get('debug_llm_scoring', False)
        self.debug_semantic_scores = config['policy'].get('debug_semantic_scores', False)
        self.debug_set_blocked = config['policy'].get('debug_set_blocked', False)
        self.debug_llm_category_scores = config['policy'].get('debug_llm_category_scores', False)
        
        # 新的综合分数计算参数（按照论文3.4节新公式）
        # 公式: S_score = [λ*S_pos + (1-λ)*U_info] * (1-S_neg)^γ - δ*U_cost
        # 其中: λ = λ_min + (λ_max - λ_min) / (1 + exp(-k*(S_max - S_th)))
        self.lambda_min = config['policy'].get('lambda_min', 0.3)
        self.lambda_max = config['policy'].get('lambda_max', 0.7)
        self.lambda_smooth_coeff = config['policy'].get('lambda_smooth_coeff', 2.0)  # k
        self.lambda_threshold = config['policy'].get('lambda_threshold', 0.3)  # S_th
        self.gamma_exponent = config['policy'].get('gamma_exponent', 2.0)  # γ
        self.delta_cost_weight = config['policy'].get('delta_cost_weight', 0.1)  # δ
        
        # 缓存机制（避免重复 LLM 调用）
        self.positive_semantic_cache: Dict[str, float] = {}  # 正向缓存 {(goal_cat, object): score}
        self.negative_semantic_cache: Dict[str, float] = {}  # 负向缓存 {(goal_cat, object): repel_score}
        self.cache_max_size = config['policy'].get('semantic_cache_max_size', 100)
        self._llm_api_calls_this_round = 0 # 本轮（判断前沿点为一轮）调用 LLM 的次数（用于调试）
        self._llm_cache_hits_this_round = 0 # 本轮命中缓存的次数（从缓存中提取的次数）
        self._last_positive_debug_stats = {
            'context_objects': 0,
            'llm_filtered': 0,
            'final_contributions': 0
        }
        self._last_negative_debug_stats = {
            'context_objects': 0,
            'llm_filtered': 0,
            'final_penalties': 0
        }
        self._last_positive_llm_details = []
        self._last_negative_llm_details = []
        self._positive_stage_categories_this_round = set()
        self._negative_stage_categories_this_round = set()
        
        # 目标类别（从外部传入）
        self.goal_category: Optional[str] = None
        
        # 提示词列表（用于通道索引到类别名称的映射）
        self.prompt_list: Optional[List[str]] = None
        self.positive_prompt_set = None
        self.negative_prompt_set = None
        # 【新增】标记是否已找到目标物体
        self.target_found = False

        # 【新增】保底模式标志：当所有前沿点耗尽后启用，行为类似目标点导航（无25步重选，到达后结束）
        self.fallback_goal_active = False
        self.fallback_goal_point = None

        # 【新增】当前目标点持久化：已选中的目标点不再更换，除非失效或被拉黑
        self.current_goal_point = None
        self.current_nav_point = None  # 与 goal_point 对应的可通行导航点

        # 策略模式切换：True=语义策略，False=纯建图探索
        self.use_semantic_policy = config['policy'].get('use_semantic_policy', True)
        if not self.use_semantic_policy:
            print("[Policy] 使用纯建图探索模式（禁用语义策略）")

    @staticmethod
    def build_coco_to_prompt_mapping(prompt_list):
        """
        功能：静态方法，根据当前 prompt_list 动态构建 COCO 80 类标签到 prompt 索引的映射字典。  
        输入：prompt_list - LLM 生成的所有提示词（正向 + 负向）     
        输出：dict[int, tuple[int, str]] -coco_class_index: (prompt_index, prompt_name)}
        """
        from utils.coco_labels import build_coco_to_prompt_mapping as _build
        return _build(prompt_list)
    
    def set_goal_category(self, goal_category: str):
        """
        功能：设置当前导航的目标类别    
        输入：目标类别  
        输出：无（设置实例变量、清空语义缓存）
        """
        self.goal_category = goal_category
        self.positive_semantic_cache.clear()  # 清空缓存
        self.negative_semantic_cache.clear()  # 清空负向缓存
        print(f"[Policy] 目标类别设置为：{goal_category}")
    
    def set_prompt_list(self, prompt_list: List[str]):
        """
        功能：设置提示词列表，用于通道索引到类别名称的映射  
        输入：prompt_list - LLM 生成的所有提示词（正向 + 负向）     
        输出：无（设置实例变量）
        """
        self.prompt_list = prompt_list
        print(f"[Policy] 提示词列表已设置，共 {len(prompt_list)} 个类别")

    def set_positive_prompts(self, positive_prompts: List[str]):
        """
        功能：设置正向提示词集合，仅这些类别会进入正向语义评分与缓存。  
        输入：positive_prompts - LLM 生成的正向提示词列表   
        输出：无（设置实例变量）
        """
        self.positive_prompt_set = {p.strip().lower() for p in positive_prompts if isinstance(p, str) and p.strip()}
        print(f"[Policy] 正向提示词集合已设置，共 {len(self.positive_prompt_set)} 个类别")

    def set_negative_prompts(self, negative_prompts: List[str]):
        """
        功能：设置负向提示词集合，仅这些类别会进入负向语义评分与缓存。  
        输入：negative_prompts - LLM 生成的负向提示词列表   
        输出：无（设置实例变量）
        """
        self.negative_prompt_set = {n.strip().lower() for n in negative_prompts if isinstance(n, str) and n.strip()}
        print(f"[Policy] 负向提示词集合已设置，共 {len(self.negative_prompt_set)} 个类别")
    
    def add_to_blacklist(self, goal_pos, point_type="前沿点"):
        """
        功能：将无法到达的前沿点或目标点加入黑名单  
        输入：goal_pos - 栅格坐标 (row, col)，(y, x)  
              point_type - 点类型描述（"前沿点"或"目标点"），默认"前沿点"
        输出：无返回值，直接修改黑名单列表
        """
        if point_type in ("目标点", "保底点"):
            self.goal_blacklist.append(np.array(goal_pos, dtype=float))
            print(f"[Policy] 🚫 {point_type} ({goal_pos[0]:.0f}, {goal_pos[1]:.0f})，加入目标黑名单 (共 {len(self.goal_blacklist)} 个)")
        else:
            self.blacklist.append(np.array(goal_pos, dtype=float))
            print(f"[Policy] 🚫 {point_type} ({goal_pos[0]:.0f}, {goal_pos[1]:.0f}) ，加入前沿黑名单 (共 {len(self.blacklist)} 个)")

    def _is_blacklisted(self, point):
        """检查某个前沿点是否在黑名单范围内"""
        for bp in self.blacklist:
            if np.linalg.norm(point - bp) < self.blacklist_radius_grid:
                return True
        return False

    def _is_goal_blacklisted(self, point):
        """检查某个目标/保底点是否在目标黑名单范围内"""
        for bp in self.goal_blacklist:
            if np.linalg.norm(point - bp) < self.blacklist_radius_grid:
                return True
        return False

    def _put_positive_semantic_cache(self, key: str, value: float):
        """
        功能：写入语义概率缓存，超限时按插入顺序淘汰最早项。
        输入：key（目标类别::单个物体名称）
            value: 语义相关度分数（0-1 之间的浮点数）
        输出：无返回值，直接修改缓存字典
        
        """
        if key not in self.positive_semantic_cache and len(self.positive_semantic_cache) >= self.cache_max_size:
            oldest_key = next(iter(self.positive_semantic_cache))
            self.positive_semantic_cache.pop(oldest_key)
        self.positive_semantic_cache[key] = float(value)

    def _put_negative_semantic_cache(self, key: str, value: float):
        """
        功能：写入负向语义概率缓存，超限时按插入顺序淘汰最早项。
        输入：key（目标类别::单个物体名称）
            value: 负向排斥分数（0-1 之间的浮点数）
        输出：无返回值，直接修改缓存字典
        """
        if key not in self.negative_semantic_cache and len(self.negative_semantic_cache) >= self.cache_max_size:
            oldest_key = next(iter(self.negative_semantic_cache))
            self.negative_semantic_cache.pop(oldest_key)
        self.negative_semantic_cache[key] = float(value)
    
    def _get_semantic_context(self, grid_map: np.ndarray, frontier_pos: np.ndarray) -> Dict[int, tuple]:
        """
        功能：获取前沿点感知半径内的语义上下文（有哪些物体类别及其强度、距离）
        
        输入：  
        grid_map: 语义地图 (栅格地图)      
        frontier_pos: 前沿点栅格坐标 (row, col)，(y, x)
        
        输出：  
        context_dict: {通道索引：(最大置信度，到前沿点距离)} 
                      感知半径内各类别的最大概率和距离（仅保留>0.65 的）
        """
        fr, fc = int(frontier_pos[0]), int(frontier_pos[1]) #提取 y 轴坐标和 x 轴坐标
        num_channels, H, W = grid_map.shape
        
        # 计算感知半径的 ROI 范围（防止越界）
        r_min = max(0, fr - self.perception_radius_grid)
        r_max = min(H, fr + self.perception_radius_grid + 1)
        c_min = max(0, fc - self.perception_radius_grid)
        c_max = min(W, fc + self.perception_radius_grid + 1)
        
        # 在 ROI 内构建圆形掩码，仅统计圆形窗口内像素
        rr, cc = np.ogrid[r_min:r_max, c_min:c_max]
        circle_mask = (rr - fr) ** 2 + (cc - fc) ** 2 <= self.perception_radius_grid ** 2

        context = {}
        
        # 遍历所有语义通道（跳过 obstacle, explored 和 wall）
        for cat_idx in range(3, num_channels):
            roi = grid_map[cat_idx, r_min:r_max, c_min:c_max]
            masked_roi = np.where(circle_mask, roi, -np.inf)
            max_prob = np.max(masked_roi)
            if not np.isfinite(max_prob):
                continue
            
            # 【修正】仅收集高置信度物体供 LLM 推理
            if max_prob > self.semantic_context_confidence_threshold:
                # 找到最大概率所在的位置，计算距离
                max_positions = np.argwhere(masked_roi == max_prob)
                # 取第一个最大值位置（相对于 ROI 左上角）
                pos_in_roi = max_positions[0]
                # 转换为全局坐标
                global_r = r_min + pos_in_roi[0]
                global_c = c_min + pos_in_roi[1]
                # 计算到前沿点的像素距离
                pixel_dist = np.sqrt((global_r - fr)**2 + (global_c - fc)**2)
                # 转换为物理距离（米）
                physical_dist = pixel_dist * self.map_resolution
                
                context[cat_idx] = (float(max_prob), float(physical_dist))
        
        return context
    
    def _llm_reasoning_single_object_positive(self, object_name: str, goal_category: str) -> float:
        """
        功能：使用 LLM 推理单个物体与目标的语义关联度
        
        输入：
            object_name: 单个物体类别名称（如"沙发"）
            goal_category: 最终目标物体名称（如"冰箱"）
        
        输出：semantic_prob: 0-1 之间的浮点数，表示该物体出现时目标也出现的条件概率
             P(target_nearby | this_object_observed)
        """
        if not self.use_llm or not self.llm_client:
            # 无 LLM 时返回默认值 0.5
            return 0.5

        # 检查缓存，避免重复调用 LLM
        cache_key = f"{goal_category.strip().lower()}::{object_name.strip().lower()}"
        if cache_key in self.positive_semantic_cache:
            self._llm_cache_hits_this_round += 1
            return self.positive_semantic_cache[cache_key]
        
        # 构建消息（合并为一段话，reasoner 无需 system 角色）
        merged_prompt = self.POSITIVE_SCORING_PROMPT.format(
            goal_category=goal_category,
            object_name=object_name,
        )
        messages = [
            {"role": "user", "content": merged_prompt}
        ]
        
        try:
            self._llm_api_calls_this_round += 1
            response = self.llm_client.client.chat.completions.create(
                model=self.llm_client.model,
                messages=messages,
                max_tokens=2000,
                temperature=0.3
            )

            message = response.choices[0].message
            answer = (message.content or "").strip()
            reasoning = getattr(message, 'reasoning_content', None) or ""

            # reasoner 模型常出现 content 为空、主要内容在 reasoning_content 的情况
            parse_text = answer if answer else reasoning

            import json
            import re
            try:
                # 1) 直接解析
                try:
                    result_dict = json.loads(parse_text)
                except json.JSONDecodeError:
                    # 2) 提取 ```json ... ``` 代码块
                    match = re.search(r'```json\s*(.*?)\s*```', parse_text, re.DOTALL)
                    if match:
                        result_dict = json.loads(match.group(1))
                    else:
                        # 3) 提取第一个 { ... } 块
                        match = re.search(r'\{.*\}', parse_text, re.DOTALL)
                        if not match:
                            raise json.JSONDecodeError("no json object found", parse_text, 0)
                        result_dict = json.loads(match.group(0))

                # 从 JSON 中直接取 score 字段（固定键，无需容错）
                if 'score' not in result_dict:
                    raise KeyError("missing 'score' key")
                value = result_dict['score']

                semantic_prob = float(value)
                semantic_prob = np.clip(semantic_prob, 0.0, 1.0)
                self._put_positive_semantic_cache(cache_key, semantic_prob)

                # 打印思维链（调试用）
                if reasoning:
                    print(f"[Policy-LLM 正向] 🤔 思维链: {reasoning[:200]}")
                if result_dict.get('reasoning'):
                    print(f"[Policy-LLM 正向] 🧠 推理: {result_dict['reasoning']}")

                return semantic_prob

            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                # 兜底：从解析文本里提取第一个数字
                match = re.search(r'(\d*\.?\d+)', parse_text)
                if match:
                    prob = float(match.group(1))
                    prob = np.clip(prob, 0.0, 1.0)
                    print(f"[Policy-LLM] ⚠️ 正向JSON解析失败，使用正则提取数字：{prob}。原始回答：'{parse_text}'")
                    self._put_positive_semantic_cache(cache_key, prob)
                    return prob

                print(f"[Policy-LLM] ⚠️ 警告：正向LLM返回格式异常，使用默认概率 0.5。原始回答：'{parse_text}'")
                return 0.5

        except Exception as e:
            print(f"[Policy-LLM] 推理失败：{e}，使用默认概率 0.5")
            return 0.5

    def _llm_reasoning_single_object_negative(self, object_name: str, goal_category: str) -> float:
        """
        功能：使用 LLM 推理单个物体与目标的负向排斥程度。

        输入：
            object_name: 单个物体类别名称
            goal_category: 最终目标物体名称

        输出：repel_prob: 0-1 之间的浮点数，越大表示越排斥（越不相关）
        """
        if not self.use_llm or not self.llm_client:
            return 0.5

        cache_key = f"{goal_category.strip().lower()}::{object_name.strip().lower()}"
        if cache_key in self.negative_semantic_cache:
            self._llm_cache_hits_this_round += 1
            return self.negative_semantic_cache[cache_key]

        # 构建消息（合并为一段话，reasoner 无需 system 角色）
        merged_prompt = self.NEGATIVE_SCORING_PROMPT.format(
            goal_category=goal_category,
            object_name=object_name,
        )
        messages = [
            {"role": "user", "content": merged_prompt}
        ]

        try:
            self._llm_api_calls_this_round += 1
            response = self.llm_client.client.chat.completions.create(
                model=self.llm_client.model,
                messages=messages,
                max_tokens=2000,
                temperature=0.3
            )

            message = response.choices[0].message
            answer = (message.content or "").strip()
            reasoning = getattr(message, 'reasoning_content', None) or ""

            # reasoner 模型常出现 content 为空、主要内容在 reasoning_content 的情况
            parse_text = answer if answer else reasoning

            import json
            import re
            try:
                # 1) 直接解析
                try:
                    result_dict = json.loads(parse_text)
                except json.JSONDecodeError:
                    # 2) 提取 ```json ... ``` 代码块
                    match = re.search(r'```json\s*(.*?)\s*```', parse_text, re.DOTALL)
                    if match:
                        result_dict = json.loads(match.group(1))
                    else:
                        # 3) 提取第一个 { ... } 块
                        match = re.search(r'\{.*\}', parse_text, re.DOTALL)
                        if not match:
                            raise json.JSONDecodeError("no json object found", parse_text, 0)
                        result_dict = json.loads(match.group(0))

                # 从 JSON 中直接取 score 字段（固定键，无需容错）
                if 'score' not in result_dict:
                    raise KeyError("missing 'score' key")
                value = result_dict['score']

                repel_prob = float(value)
                repel_prob = np.clip(repel_prob, 0.0, 1.0)
                self._put_negative_semantic_cache(cache_key, repel_prob)

                # 打印思维链（调试用）
                if reasoning:
                    print(f"[Policy-LLM 负向] 🤔 思维链: {reasoning[:200]}")
                if result_dict.get('reasoning'):
                    print(f"[Policy-LLM 负向] 🧠 推理: {result_dict['reasoning']}")

                return repel_prob

            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                # 兜底：从解析文本里提取第一个数字
                match = re.search(r'(\d*\.?\d+)', parse_text)
                if match:
                    prob = float(match.group(1))
                    prob = np.clip(prob, 0.0, 1.0)
                    print(f"[Policy-LLM] ⚠️ 负向JSON解析失败，使用正则提取数字：{prob}。原始回答：'{parse_text}'")
                    self._put_negative_semantic_cache(cache_key, prob)
                    return prob

                print(f"[Policy-LLM] ⚠️ 警告：负向LLM返回格式异常，使用默认排斥分 0.5。原始回答：'{parse_text}'")
                return 0.5

        except Exception as e:
            print(f"[Policy-LLM] 负向推理失败：{e}，使用默认排斥分 0.5")
            return 0.5

    def _calculate_positive_score(self, context: Dict[int, tuple]) -> float:
        """
        功能：计算正向得分（基于 LLM 推理 + 距离衰减）
        
        根据研究计划 3.4 节：
        单个物体贡献 = 概率 × 距离衰减函数
        距离衰减函数：f(d) = 1 - d/R (R=3m 感知半径)
        最终得分 = Σ(贡献值)，但仅计入>0.2 的贡献
        
        输入：context: {类别: (置信度, 与前沿点距离)} 语义上下文（含距离信息）
        
        输出：s_pos: 最终正向得分 (0-1)
        """
        if not context:
            self._last_positive_debug_stats = {
                'context_objects': 0,
                'llm_filtered': 0,
                'final_contributions': 0
            }
            self._last_positive_llm_details = []
            return 0.0
        
        # 【关键修正】将通道索引转换为真实的类别名称
        if self.prompt_list is None:
            raise RuntimeError("[Policy] prompt_list 未设置！请先调用 set_prompt_list() 初始化提示词列表")
        
        # idx-2 是因为 grid_map 的 channel 0,1 是 obstacle 和 explored
        # context_items 存储每个物体的完整信息：{channel_idx: (visual_confidence, distance, category_name)}
        context_items = {}
        for idx in context.keys():
            if (idx - 2) < len(self.prompt_list):
                cat_name = self.prompt_list[idx - 2]
                # 【新增】如果设置了正向提示词集合，且当前类别不在集合中，则跳过该物体（不进入 LLM 推理和得分计算）
                if self.positive_prompt_set is not None and cat_name.strip().lower() not in self.positive_prompt_set:
                    continue
                self._positive_stage_categories_this_round.add(cat_name)
                context_items[idx] = (*context[idx], cat_name)
        context_obj_count = len(context_items)
        
        # 【核心算法】对每个物体独立调用 LLM，计算其单独的语义关联概率
        # 然后乘以视觉置信度和距离衰减，得到该物体的贡献值
        perception_radius = self.perception_radius_m  # R = 3m
        contributions = []
        llm_filtered_count = 0
        positive_details = []
        
        for cat_idx, (visual_confidence, distance, obj_name) in context_items.items():
            # 单独为该物体调用 LLM，获取其与目标的语义关联度
            semantic_prob = self._llm_reasoning_single_object_positive(obj_name, self.goal_category)

            # 计算距离衰减函数：f(d) = 1 - d/R
            decay = max(0.0, 1.0 - (distance / perception_radius))

            # 计算该物体的综合贡献：先乘积，再开三次方
            raw_contribution = semantic_prob * visual_confidence * decay
            contribution = np.cbrt(raw_contribution)

            is_kept = semantic_prob > self.positive_contribution_threshold
            positive_details.append({
                'name': obj_name,
                'llm_score': float(semantic_prob),
                'confidence': float(visual_confidence),
                'distance_decay': float(decay),
                'kept': bool(is_kept),
                'contribution': float(contribution)
            })

            # 先基于 LLM 语义分数做阈值过滤
            if semantic_prob <= self.positive_contribution_threshold:
                llm_filtered_count += 1
                continue

            # LLM 语义分数通过阈值后，纳入 Noisy-OR 贡献
            contributions.append(contribution)

        self._last_positive_debug_stats = {
            'context_objects': context_obj_count,
            'llm_filtered': llm_filtered_count,
            'final_contributions': len(contributions)
        }
        self._last_positive_llm_details = positive_details
        
        # 【研究计划 3.4 节】使用 Noisy-OR 模型计算最终得分
        # Noisy-OR: P = 1 - Π(1 - p_i)，其中 p_i 是每个物体的贡献值
        # 直观含义：多个证据中至少有一个为真的概率
        if len(contributions) == 0:
            return 0.0
        
        # 计算所有 (1 - p_i) 的乘积
        product_of_complements = 1.0
        for contrib in contributions:
            product_of_complements *= (1.0 - contrib)
        
        # Noisy-OR 最终得分
        final_score = 1.0 - product_of_complements
        
        return np.clip(final_score, 0.0, 1.0)
    
    def _calculate_negative_score(self, context: Dict[int, tuple]) -> float:
        """
        功能：计算负向得分（排斥物体惩罚）
        
        根据研究计划 3.4 节：
        负向得分 = Σ(置信度 × 惩罚权重 × 距离衰减函数)
        
        输入：
            context: {通道索引：(置信度, 与前沿点距离)}
        
        输出：
            s_neg: 负向得分 (0-1)，越高表示越不可能
        """
        if not context:
            # 没有任何上下文时，负向得分为0（不产生排斥），同时记录调试信息
            self._last_negative_debug_stats = {
                'context_objects': 0,
                'llm_filtered': 0,
                'final_penalties': 0
            }
            self._last_negative_llm_details = []
            return 0.0

        if self.prompt_list is None:
            raise RuntimeError("[Policy] prompt_list 未设置！请先调用 set_prompt_list() 初始化提示词列表")

        context_items = {}
        for idx in context.keys():
            if (idx - 2) < len(self.prompt_list):
                cat_name = self.prompt_list[idx - 2]
                if self.negative_prompt_set is not None and cat_name.strip().lower() not in self.negative_prompt_set:
                    continue
                self._negative_stage_categories_this_round.add(cat_name)
                context_items[idx] = (*context[idx], cat_name)

        if len(context_items) == 0:
            self._last_negative_debug_stats = {
                'context_objects': 0,
                'llm_filtered': 0,
                'final_penalties': 0
            }
            self._last_negative_llm_details = []
            return 0.0

        perception_radius = self.perception_radius_m
        penalties = []
        negative_details = []
        llm_filtered_count = 0

        for cat_idx, (visual_confidence, distance, obj_name) in context_items.items():
            repel_prob = self._llm_reasoning_single_object_negative(obj_name, self.goal_category)

            decay = max(0.0, 1.0 - (distance / perception_radius))
            raw_penalty = repel_prob * visual_confidence * decay
            penalty = np.cbrt(raw_penalty)

            is_kept = repel_prob > self.negative_penalty_threshold
            negative_details.append({
                'name': obj_name,
                'llm_score': float(repel_prob),
                'confidence': float(visual_confidence),
                'distance_decay': float(decay),
                'kept': bool(is_kept),
                'penalty': float(penalty)
            })

            # 越不相关（排斥分高）才纳入负向惩罚
            if repel_prob <= self.negative_penalty_threshold:
                llm_filtered_count += 1
                continue
            penalties.append(penalty)

        self._last_negative_llm_details = negative_details
        self._last_negative_debug_stats = {
            'context_objects': len(context_items),
            'llm_filtered': llm_filtered_count,
            'final_penalties': len(penalties)
        }

        if len(penalties) == 0:
            return 0.0

        product_of_complements = 1.0
        for p in penalties:
            product_of_complements *= (1.0 - p)

        s_neg = 1.0 - product_of_complements
        return np.clip(s_neg, 0.0, 1.0)
    
    def _calculate_information_gain(self, grid_map: np.ndarray, frontier_pos: np.ndarray) -> float:
        """
        功能：计算信息增益（前沿点附近未知区域数量）
        
        输入：
            grid_map: [num_channels, H, W]
            frontier_pos: 前沿点坐标
        
        输出：
            u_info: 归一化的信息增益 (0-1)
        """
        fr, fc = int(frontier_pos[0]), int(frontier_pos[1]) #提取 y 轴坐标和 x 轴坐标
        explored_map = grid_map[1]  # channel 1 是 explored
        
        # 统计前沿点周围未探索的像素数量（窗口大小由配置参数决定）
        window_size = self.information_gain_window_size
        r_min = max(0, fr - window_size)
        r_max = min(explored_map.shape[0], fr + window_size)
        c_min = max(0, fc - window_size)
        c_max = min(explored_map.shape[1], fc + window_size)
        
        local_explored = explored_map[r_min:r_max, c_min:c_max]

        # 使用圆形窗口统计信息增益，避免方形窗口引入远角噪声
        rr, cc = np.ogrid[r_min:r_max, c_min:c_max]
        circle_mask = (rr - fr) ** 2 + (cc - fc) ** 2 <= window_size ** 2

        if not np.any(circle_mask):
            return 0.0

        unexplored_ratio = 1.0 - np.mean(local_explored[circle_mask] > 0.5)
        
        return float(unexplored_ratio)
    
    def _calculate_movement_cost(self, frontier_pos: np.ndarray, agent_pos: np.ndarray, 
                                 max_distance: float) -> float:
        """
        功能：计算移动成本（距离智能体的距离）
        
        输入：
            frontier_pos: 前沿点坐标
            agent_pos: 智能体坐标
            max_distance: 所有前沿点中的最大距离
        
        输出：
            u_cost: 归一化的距离值 (0-1)，用于在综合得分中减去
        """
        dist = np.linalg.norm(frontier_pos - agent_pos) # 计算欧氏距离
        
        if max_distance < 1e-6:
            return 0.0
        
        # 直接返回归一化距离（在综合得分中减去此值，距离越远惩罚越大）
        u_cost = dist / max_distance
        return float(u_cost)
    
    def _compute_adaptive_weights(self, all_semantic_scores: np.ndarray) -> Tuple[float, float, float]:
        """
        功能：计算自适应权重 λ（根据文档3.4节新公式）
        
        公式: λ = λ_min + (λ_max - λ_min) / (1 + exp(-k*(S_max - S_th)))
        
        输入：
            all_semantic_scores: 所有前沿点的语义正向得分数组 S_pos
        
        输出：
            (lambda_val, gamma_val, delta_val): λ、γ、δ 参数值
        """
        # 如果没有任何前沿点有语义得分，则使用默认权重（倾向信息增益）
        if len(all_semantic_scores) == 0:
            return self.lambda_min, self.gamma_exponent, self.delta_cost_weight
        
        S_max = np.max(all_semantic_scores)
        
        # 计算 λ：S形曲线
        # 当 S_max 很低时（< S_th），λ ≈ λ_min（优先信息增益）
        # 当 S_max 很高时（> S_th），λ ≈ λ_max（优先语义）
        exp_term = np.exp(-self.lambda_smooth_coeff * (S_max - self.lambda_threshold))
        lambda_val = self.lambda_min + (self.lambda_max - self.lambda_min) / (1.0 + exp_term)
        
        print(
            f"[Policy] 自适应权重计算: S_max={S_max:.4f},S_th={self.lambda_threshold:.4f}, "
            f"λ={lambda_val:.4f} (在[{self.lambda_min:.2f}, {self.lambda_max:.2f}]范围内)"
        )
        
        return lambda_val, self.gamma_exponent, self.delta_cost_weight
    
    def _find_nearest_accessible_point(self, grid_map: np.ndarray, target_map: np.ndarray, 
                                       agent_pos: np.ndarray,
                                       use_raw_probability: bool = False) -> Optional[np.ndarray]:
        """
        功能：找到目标区域中离智能体最近的可达点
        
        输入：
            grid_map: 栅格地图
            target_map: 目标物体的二值图 [H, W]
            agent_pos: 智能体坐标 (row, col)
            use_raw_probability: 若为 True，则跳过连通域过滤，直接在所有概率>0 的位置上搜索
        
        输出：
            nearest_point: 最近可达点坐标，若无则返回 None
        """
        obstacle_map = grid_map[0]
        explored_map = grid_map[1]
        wall_map = grid_map[2] if grid_map.shape[0] > 2 else np.zeros_like(obstacle_map)
        # 对墙壁做闭运算，闭合细小缝隙，防止 BFS 钻墙
        wall_closed = cv2.morphologyEx((wall_map > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0.5
        # bfs_cross_wall_passages=True 时 BFS 完全无视墙壁障碍物（可穿越墙体通道）
        # bfs_cross_wall_passages=False 时墙壁闭运算后视为障碍物（原始行为，默认值）
        wall_obstacle = wall_closed if self.bfs_cross_wall_passages else np.zeros_like(wall_closed, dtype=bool)

        if use_raw_probability:
            # 保底模式：不设阈值，所有概率 > 0 的像素都作为种子
            target_binary = (target_map > 0).astype(np.uint8)
        else:
            # 1. 基于连通域面积过滤目标图，避免单点噪声触发
            target_binary = self._build_target_connected_mask(target_map).astype(np.uint8)

        # 2. 将障碍物按机器人底盘半径膨胀
        #    机器人底盘半径 0.18m，地图分辨率 self.map_resolution m/pixel
        #    计算: 0.18 / 0.05 = 3.6 → ceil = 4 像素
        robot_radius_px = int(np.ceil(0.18 / self.map_resolution))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*robot_radius_px+1, 2*robot_radius_px+1))
        obstacle_dilated = cv2.dilate((obstacle_map > 0.5).astype(np.uint8), kernel) > 0

        # 在 explored_map 的本地副本上将目标区域周围小范围标记为已探索
        # 避免深度相机盲区缝隙导致 BFS 无法从目标种子点向外扩展
        target_coords = np.argwhere(target_binary > 0)
        explored_local = explored_map.copy()
        if len(target_coords) > 0:
            blind_radius_px = max(self.blind_radius_px, robot_radius_px)
            center_r = int(np.mean(target_coords[:, 0]))
            center_c = int(np.mean(target_coords[:, 1]))
            eh, ew = explored_map.shape
            rr, cc = np.ogrid[-center_r:eh-center_r, -center_c:ew-center_c]
            blind_mask = rr*rr + cc*cc <= blind_radius_px * blind_radius_px
            explored_local[blind_mask] = 1.0

        # 3. 用 BFS 从目标区域向外逐层扩展，寻找最佳可达点
        #    （机器人底盘圆形区域完全无障碍 + 已探索）
        #    优先选择 agent→目标连线上的可达点，使导航路径更直接
        if len(target_coords) == 0:
            return None

        h, w = target_binary.shape
        visited = np.zeros((h, w), dtype=bool)

        # 初始化 BFS 队列（所有目标点为起始层）
        queue = deque()
        for r, c in target_coords:
            if 0 <= r < h and 0 <= c < w and not visited[r, c]:
                visited[r, c] = True
                queue.append((r, c))

        # 4-连通方向（上下左右）—— 原始 BFS 等概率扩展
        dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        # 计算目标中心，用于判断 BFS 弹出点属于哪个方向
        target_center_r = float(np.mean(target_coords[:, 0]))
        target_center_c = float(np.mean(target_coords[:, 1]))

        def get_direction(r, c):
            dr = r - target_center_r
            dc = c - target_center_c
            if abs(dr) >= abs(dc):
                return 'down' if dr > 0 else 'up'
            else:
                return 'right' if dc > 0 else 'left'

        # 每个方向记录第一个可达点
        dir_first_reachable = {}  # dir_key -> (dist_to_agent, r, c)
        max_bfs_layers = 80  # 最多搜 80 层（= 4m，0.05m/pixel）

        layer_size = len(queue)
        layers_done = 0

        while queue and layers_done <= max_bfs_layers:
            r, c = queue.popleft()
            layer_size -= 1

            # 可达性检查
            if explored_local[r, c] > 0 and not obstacle_dilated[r, c] and not wall_obstacle[r, c]:
                if len(self.goal_blacklist) == 0 or not self._is_goal_blacklisted(np.array([r, c])):
                    d = get_direction(r, c)
                    if d not in dir_first_reachable:
                        dist = math.hypot(r - agent_pos[0], c - agent_pos[1])
                        dir_first_reachable[d] = (dist, r, c)

            # 原始 4 方向等概率扩展
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and explored_local[nr, nc] > 0 and not wall_obstacle[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))

            # 一层结束
            if layer_size == 0 and queue:
                layer_size += len(queue)
                layers_done += 1
                # 四个方向都找到可达点了，无需继续扩展
                if len(dir_first_reachable) >= 4:
                    break

        # 从四个方向的可达点中，选离 agent 最近的
        if dir_first_reachable:
            best = min(dir_first_reachable.values(), key=lambda x: x[0])
            return np.array([best[1], best[2]], dtype=np.int32)

        # BFS 全图未找到可达点
        return None

    def _build_target_connected_mask(self, target_map: np.ndarray) -> np.ndarray:
        """
        功能：将目标通道转为连通域掩码，只保留面积达到阈值的连通域。

        输入：target_map: 目标类别概率图 [H, W]

        输出：valid_mask: bool 掩码，True 表示属于有效连通域
        """
        # 将目标概率图转换为二值图，阈值为 self.target_detection_threshold
        binary = (target_map > self.target_detection_threshold).astype(np.uint8)
        if np.count_nonzero(binary) == 0:
            return np.zeros_like(binary, dtype=bool)

        # 使用 OpenCV 的 connectedComponentsWithStats 获取连通域信息，八连通域
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        valid_mask = np.zeros_like(binary, dtype=bool) # 初始化全 False 的掩码
        # 从 label_id=1 开始遍历（label_id=0 是背景），检查每个连通域的面积
        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area >= self.target_min_connected_area:
                valid_mask[labels == label_id] = True
        return valid_mask

    def is_target_on_map(self, target_map: np.ndarray) -> bool:
        """
        功能：判断地图上是否存在满足最小连通域面积要求的目标区域。  
        输入：target_map: 目标类别概率图 [H, W]     
        输出：bool - True 表示存在有效目标区域，False 表示不存在
        """
        return bool(np.any(self._build_target_connected_mask(target_map)))
    
    def _get_target_channel_index(self, goal_category: str, prompt_list: List[str]) -> int:
        """
        功能：根据目标类别名称获取其在 grid_map 中对应的语义通道索引

        输入：
            goal_category: 目标类别名称
            prompt_list: 所有提示词列表
        
        输出：
            channel_idx: grid_map 中的通道索引（= 3 + prompt_index）
        """
        # 精确匹配策略：仅当提示词与目标类别完全相同（忽略大小写与首尾空格）才认为命中
        goal_lower = goal_category.lower() # 将目标类别转换为小写，方便匹配
        
        # 遍历 prompt_list，找到第一个与 goal_category 精确相等的提示词索引
        for i, prompt in enumerate(prompt_list):
            if goal_lower == prompt.strip().lower():
                return 3 + i
        
        # 若未找到精确匹配，回退到第一个语义通道，并打印告警避免静默误判
        print(f"[Policy] ⚠️ 未找到目标类别 '{goal_category}' 的精确提示词匹配，回退到第一个语义通道")
        return 3

    def _select_fallback_goal(self, grid_map: np.ndarray, agent_pos: np.ndarray,
                               prompt_list: List[str], num_channels: int) -> Optional[np.ndarray]:
        """
        功能：在全图寻找目标概率最大处，避开黑名单，选择下一个保底点。

        输入：
            grid_map: 语义地图
            agent_pos: 智能体位置
            prompt_list: 提示词列表
            num_channels: 通道数

        输出：
            point: 保底点坐标，若无可用点则返回 None
        """
        if self.goal_category is None or prompt_list is None:
            return None

        goal_ch_idx = self._get_target_channel_index(self.goal_category, prompt_list)
        if goal_ch_idx >= num_channels:
            return None

        target_map = grid_map[goal_ch_idx]
        trial_map = target_map.copy()

        for attempt in range(10):
            max_val = np.max(trial_map)
            if max_val <= 0:
                print(f"[Policy] ⚠️ 目标概率最大处尝试 {attempt} 次后无剩余区域")
                break
            max_loc = np.unravel_index(np.argmax(trial_map), trial_map.shape)
            print(f"[Policy] 🔍 全图目标概率最大处：({max_loc[0]},{max_loc[1]})（概率={max_val:.3f}），尝试前往...")
            nearest = self._find_nearest_accessible_point(
                grid_map, trial_map, agent_pos, use_raw_probability=True
            )
            if nearest is not None and self._is_goal_blacklisted(nearest):
                print(f"[Policy] ⚠️ 可达点 {nearest} 已在黑名单中，擦除该区域重试...")
                r, c = nearest
                r0, r1 = max(0, r-3), min(trial_map.shape[0], r+4)
                c0, c1 = max(0, c-3), min(trial_map.shape[1], c+4)
                trial_map[r0:r1, c0:c1] = 0
                continue
            if nearest is not None:
                print(f"[Policy] → 进入保底模式：前往可达点 {nearest}")
                self.fallback_goal_active = True
                self.fallback_goal_point = nearest
                return nearest
            else:
                print(f"[Policy] ⚠️ 目标概率最大处无可达路径")
                break

        return None

    
    def _select_goal_pure_exploration(self, grid_map: np.ndarray, frontiers: np.ndarray, 
                                       agent_grid_pos: np.ndarray) -> np.ndarray:
        """
        纯建图探索模式（原始逻辑）：
        1. 始终前往最近的"前沿点"(Frontier)，直到把房间跑遍
        2. 跳过黑名单中的前沿点（已尝试但无法到达的点）
        3. 不考虑语义信息，纯粹几何探索
        
        输入：
            grid_map: [num_channels, H, W] 语义地图
            frontiers: [N, 2] 前沿点坐标数组
            agent_grid_pos: [2] 智能体栅格坐标
        
        输出：
            goal: [2] 选中的目标点坐标
        """
        agent_pos = np.array(agent_grid_pos)
        
        # 0. 过滤黑名单中的前沿点
        if len(frontiers) > 0 and len(self.blacklist) > 0:
            not_blacklisted = np.array([not self._is_blacklisted(f) for f in frontiers])
            if np.any(not_blacklisted):
                # 有未加黑名单的前沿点，过滤掉被黑名单覆盖的点
                frontiers = frontiers[not_blacklisted]
            else:
                # 所有前沿点都在黑名单中，先请求主循环旋转一周尝试发现新前沿点
                # （旋转后若仍无新前沿点，再由 main.py 调用 blacklist_rotation_done 执行清空逻辑）
                if not self.blacklist_rotation_pending:
                    self.blacklist_rotation_pending = True
                    print(f"[Policy] 所有前沿点均在黑名单中，请求主循环旋转一周探索新前沿点...")
                return agent_pos

        # 1. 如果没有前沿点了，说明全图都跑完了
        if len(frontiers) == 0:
            print("[Policy] 全图探索完毕 (无前沿点)，停止。")
            self.exploration_complete = True
            return agent_pos # 返回当前位置，让导航模块发出 Stop 动作

        # 计算所有前沿点到机器人的距离
        dists = np.linalg.norm(frontiers - agent_pos, axis=1)

        # 2. 过滤噪点：太近的前沿点通常是传感器噪声或死角，去了也没用
        # 4.0 grid units * 0.05m/unit = 0.2m
        min_dist_threshold = 30
        valid_mask = dists > min_dist_threshold

        if np.any(valid_mask):
            # 从有效的远距离点中，选一个最近的 (Greedy Approach)
            valid_frontiers = frontiers[valid_mask]
            valid_dists = dists[valid_mask]

            # 这里也可以改为 argmax(valid_dists) 来尝试"最远探索"，跑得更开
            closest_idx = np.argmin(valid_dists)

            goal = valid_frontiers[closest_idx]
            print(f"[Policy-纯建图] 正在全图建图... 前往最近前沿点 (距离 {valid_dists[closest_idx]:.1f})")
            return goal

        # 3. 兜底逻辑：如果所有点都很近 (陷入局部死胡同)
        # 这通常发生在：
        #   - 清空黑名单后仍无有效前沿点
        #   - 或智能体陷入局部无法探索更远的地方
        # 强制选最远的那个，试图把机器人拉出死角
        print("[Policy-纯建图] 陷入局部（无有效远距离前沿），尝试前往最远边界...")
        farthest_idx = np.argmax(dists)
        return frontiers[farthest_idx]

    def blacklist_rotation_done(self) -> bool:
        """
        主循环旋转一周后仍未发现新前沿点时调用此方法。
        执行原来的黑名单清空逻辑：累加清空计数、检查探索完成条件、清空黑名单。
        
        返回：
            True  — 继续探索（已清空黑名单，可重新选择前沿点）
            False — 探索完毕（已达到清空上限）
        """
        self.blacklist_rotation_pending = False
        self.blacklist_clear_count += 1
        print(f"[Policy] 旋转一周未发现新前沿点，清空黑名单重新尝试... (累积清空 {self.blacklist_clear_count} 次)")

        if self.blacklist_clear_count >= self.blacklist_clear_limit:
            print(f"[Policy] 累积清空黑名单 {self.blacklist_clear_count} 次，不再旋转重试，交由主流程尝试保底模式。")
            self.blacklist.clear()
            return True

        self.blacklist.clear()
        return True

    def select_goal(self, grid_map: np.ndarray, frontiers: np.ndarray,
                    agent_grid_pos: np.ndarray, prompt_list: List[str] = None,
                    target_on_map: bool = False) -> np.ndarray:
        """
        主选择逻辑：根据配置参数选择使用语义策略或纯建图探索
        
        输入：
            grid_map: [num_channels, H, W] 语义地图
            frontiers: [N, 2] 前沿点坐标数组
            agent_grid_pos: [2] 智能体栅格坐标
            prompt_list: 所有语义提示词列表（用于确定目标通道索引）
            target_on_map: 当前地图上是否已检测到目标（由 main 进行检查后传入）
        
        输出：
            goal: [2] 选中的目标点坐标
        """
        # 根据配置参数选择模式
        if not self.use_semantic_policy:
            # ======== 纯建图探索模式 ========
            return self._select_goal_pure_exploration(grid_map, frontiers, agent_grid_pos)
        else:
            # ======== 语义策略模式 ========
            num_channels, H, W = grid_map.shape
            agent_pos = np.array(agent_grid_pos)

            # ==================== 步骤 0: 保底模式（前沿点耗尽后的持久化追踪） ====================
            if self.fallback_goal_active and self.fallback_goal_point is not None:
                # 如果目标已在地图上，退出保底模式让给目标导航
                if target_on_map:
                    self.fallback_goal_active = False
                    self.fallback_goal_point = None
                else:
                    # 检查保底点是否已被加入黑名单（由于规划失败/碰撞不可达）
                    if self._is_goal_blacklisted(self.fallback_goal_point):
                        print(f"[Policy] 🚫 保底目标点 {self.fallback_goal_point} 已被标记为不可达，立即重选...")
                        # 保底模式不清除 fallback_goal_active，继续选下一个保底点
                        # 只有没有可用保底点了才退出保底模式
                        next_fallback = self._select_fallback_goal(grid_map, agent_pos, prompt_list, num_channels)
                        if next_fallback is not None:
                            self.fallback_goal_point = next_fallback
                            return next_fallback
                        # 无可用保底点，结束回合
                        print("[Policy] 保底点已耗尽，停止回合。")
                        self.fallback_goal_active = False
                        self.fallback_goal_point = None
                        self.exploration_complete = True
                        return agent_pos
                    else:
                        # 计算到保底目标点的距离
                        dist_grid = np.linalg.norm(self.fallback_goal_point - agent_pos)
                        dist_m = dist_grid * self.map_resolution
                        print(f"[Policy] 🔄 保底模式追踪中，距离目标 {dist_m:.2f}米")

                        # 到达判定与验证旋转由 main.py 处理
                        if self.fallback_goal_point is not None:
                            return self.fallback_goal_point
            # ==================== 步骤 1: 目标点导航（由 main 每步先做目标存在检查后触发） ====================
            if target_on_map and self.goal_category is not None and prompt_list is not None:
                goal_channel_idx = self._get_target_channel_index(self.goal_category, prompt_list)

                if goal_channel_idx < num_channels:
                    target_map = grid_map[goal_channel_idx]
                    print(f"[Policy] ✅ 语义地图上已发现目标类别 '{self.goal_category}'（通道{goal_channel_idx}）")

                    # ---- 持久化目标点检查：当前目标点未失效时直接沿用 ----
                    if self.current_goal_point is not None:
                        gp = self.current_goal_point
                        r, c = int(gp[0]), int(gp[1])
                        if not self._is_goal_blacklisted(gp):
                            # 先检查单点；若不通过则在小邻域内搜索
                            target_val = target_map[r, c]
                            best_r, best_c = r, c
                            if target_val <= self.target_detection_threshold:
                                # 在 9x9 邻域内搜索最佳目标像素
                                r0 = max(0, r - 3)
                                r1 = min(target_map.shape[0], r + 4)
                                c0 = max(0, c - 3)
                                c1 = min(target_map.shape[1], c + 4)
                                window = target_map[r0:r1, c0:c1]
                                max_idx = np.unravel_index(np.argmax(window), window.shape)
                                nr, nc = r0 + max_idx[0], c0 + max_idx[1]
                                if target_map[nr, nc] > self.target_detection_threshold:
                                    best_r, best_c = nr, nc
                                    target_val = target_map[nr, nc]

                            if target_val > self.target_detection_threshold:
                                valid_mask = self._build_target_connected_mask(target_map)
                                if valid_mask is not None and valid_mask[best_r, best_c]:
                                    # 更新 current_goal_point 到最佳像素位置（抗抖动）
                                    self.current_goal_point = np.array([best_r, best_c], dtype=np.int32)
                                    # 沿用该目标点
                                    if self.current_nav_point is not None:
                                        # 使用可通行导航点计算距离和返回值
                                        nav_gp = self.current_nav_point
                                        dist_grid = np.linalg.norm(nav_gp - agent_pos)
                                        dist_m = dist_grid * self.map_resolution
                                        print(f"[Policy] ✅ 沿用目标点 {self.current_goal_point}（导航点 {nav_gp}，距离 {dist_m:.2f}米）")
                                        if dist_m <= self.target_arrival_threshold_m:
                                            print(f"[Policy] 🎯 已到达当前目标点！距离 {dist_m:.2f}米 (< {self.target_arrival_threshold_m}米阈值)")
                                            self.exploration_complete = True
                                            return agent_pos
                                        return nav_gp
                                    else:
                                        # 退化情况：没有导航点，回退到 goal_point
                                        dist_grid = np.linalg.norm(self.current_goal_point - agent_pos)
                                        dist_m = dist_grid * self.map_resolution
                                        print(f"[Policy] ✅ 沿用目标点（无导航点备用）{self.current_goal_point}（距离 {dist_m:.2f}米）")
                                        if dist_m <= self.target_arrival_threshold_m:
                                            print(f"[Policy] 🎯 已到达当前目标点！距离 {dist_m:.2f}米 (< {self.target_arrival_threshold_m}米阈值)")
                                            self.exploration_complete = True
                                            return agent_pos
                                        return self.current_goal_point
                            print(f"[Policy] 🔄 当前目标点 {gp} 已失效（置信度={target_val:.3f}），重新选择...")
                        else:
                            print(f"[Policy] 🔄 当前目标点 {gp} 已被拉黑，重新选择...")
                        self.current_goal_point = None  #持久化检查点
                        self.current_nav_point = None  #实际导航点

                    # 先找到离智能体最近的可达点
                    nearest_point = self._find_nearest_accessible_point(
                        grid_map, target_map, agent_pos
                    )

                    if nearest_point is not None:
                        # 在 nearest_point 邻域内找最近的高置信度目标像素作为持久化检查点（9*9领域寻找）
                        r0 = max(0, int(nearest_point[0]) - 4)
                        r1 = min(target_map.shape[0], int(nearest_point[0]) + 5)
                        c0 = max(0, int(nearest_point[1]) - 4)
                        c1 = min(target_map.shape[1], int(nearest_point[1]) + 5)
                        window = target_map[r0:r1, c0:c1]
                        max_idx = np.unravel_index(np.argmax(window), window.shape)
                        best_r, best_c = r0 + max_idx[0], c0 + max_idx[1]

                        if target_map[best_r, best_c] > self.target_detection_threshold:
                            # 连通域校验：确保该像素属于面积达标的目标连通区域
                            valid_mask = self._build_target_connected_mask(target_map)
                            if valid_mask is not None and valid_mask[best_r, best_c]:
                                # 保存目标像素作为持久化检查点
                                self.current_goal_point = np.array([best_r, best_c], dtype=np.int32)
                            else:
                                # 满足置信度阈值但不满足连通域面积要求，视为孤立噪点，回退到 nearest_point
                                self.current_goal_point = nearest_point
                        else:
                            # 备用：邻域内无目标像素，仍用 nearest_point
                            self.current_goal_point = nearest_point
                        # 保存可通行导航点
                        self.current_nav_point = nearest_point

                        # 计算智能体到可达点的距离
                        dist_grid = np.linalg.norm(nearest_point - agent_pos)
                        dist_m = dist_grid * self.map_resolution

                        print(f"[Policy] 最近可达点距离：{dist_m:.2f}米")

                        # 【关键判断】如果已经足够接近可达点，认为已到达
                        if dist_m <= self.target_arrival_threshold_m:
                            print(f"[Policy] 🎯 已到达目标位置！距离仅 {dist_m:.2f}米 (< {self.target_arrival_threshold_m}米阈值)")
                            self.exploration_complete = True
                            return agent_pos  # 返回可达点作为最终目标位置

                        # 否则，导航到该可达点
                        print(f"[Policy] 前往最近可达点：{nearest_point}")
                        return nearest_point
                    else:
                        print(
                            f"[Policy] ⚠️ 语义地图上已发现目标类别 '{self.goal_category}'，"
                            f"但无法找到通往该目标的可达路径，回退到前沿点探索。"
                        )
                        # 不终止，回退到前沿点探索（步骤 2）
            
            # ==================== 步骤 2: 无目标，使用前沿点探索 ====================
            
            # 0. 过滤黑名单
            if len(frontiers) > 0 and len(self.blacklist) > 0:
                not_blacklisted = np.array([not self._is_blacklisted(f) for f in frontiers])
                if np.any(not_blacklisted):
                    frontiers = frontiers[not_blacklisted]
                else:
                    # 所有前沿点都在黑名单中
                    if self.blacklist_clear_count >= self.blacklist_clear_limit:
                        # 已累积清空黑名单 3 次仍无有效前沿 → 进入保底模式
                        print(f"[Policy] 累积清空黑名单已达 {self.blacklist_clear_count} 次，进入保底模式（目标概率导航）...")
                        fallback = self._select_fallback_goal(grid_map, agent_pos, prompt_list, num_channels)
                        if fallback is not None:
                            return fallback
                        print("[Policy] 保底模式无可用目标点，探索完成")
                        self.exploration_complete = True
                        return agent_pos

                    # 还在旋转清黑名单阶段 → 请求旋转
                    if not self.blacklist_rotation_pending:
                        self.blacklist_rotation_pending = True
                        print(f"[Policy] 所有前沿点均在黑名单中，请求主循环旋转一周探索新前沿点... (累积已清空 {self.blacklist_clear_count}/{self.blacklist_clear_limit} 次)")
                    return agent_pos
            
            # 1. 无前沿点
            if len(frontiers) == 0:
                print("[Policy] 无前沿点，探索完成")
                self.exploration_complete = True
                return agent_pos
            
            # 2. 计算每个前沿点的综合得分
            print(f"[Policy] 正在评估 {len(frontiers)} 个前沿点...")

            # 重置本轮 LLM 调试计数
            self._llm_api_calls_this_round = 0
            self._llm_cache_hits_this_round = 0
            
            # 预计算最大距离（用于归一化）
            dists = np.linalg.norm(frontiers - agent_pos, axis=1)
            max_distance = np.max(dists) if len(dists) > 0 else 1.0
            
            semantic_scores = []
            negative_scores = []
            info_gains = []
            move_costs = []
            total_context_objects = 0 # 本轮评估的前沿点总语义上下文对象数量（用于调试）
            self._positive_stage_categories_this_round = set()
            self._negative_stage_categories_this_round = set()
            
            for i, frontier in enumerate(frontiers):
                # A. 语义上下文
                context = self._get_semantic_context(grid_map, frontier)
                total_context_objects += len(context)
                
                # B. 正向得分
                s_pos = self._calculate_positive_score(context)
                semantic_scores.append(s_pos)

                if self.debug_semantic_scores:
                    print(
                        f"    [s_pos调试] 上下文对象={self._last_positive_debug_stats['context_objects']}, "
                        f"LLM阈值过滤={self._last_positive_debug_stats['llm_filtered']}, "
                        f"最终贡献数={self._last_positive_debug_stats['final_contributions']}"
                    )

                if self.debug_llm_category_scores:
                    if len(self._last_positive_llm_details) == 0:
                        print("    [LLM-类别打分-正向] []")
                    else:
                        positive_line = ", ".join(
                            [
                                f"{d['name']}: llm={d['llm_score']:.3f}, conf={d['confidence']:.3f}, decay={d['distance_decay']:.3f}, kept={d['kept']}, contrib={d['contribution']:.3f}"
                                for d in self._last_positive_llm_details
                            ]
                        )
                        print(f"    [LLM-类别打分-正向] {positive_line}")
                
                # C. 负向得分
                s_neg = self._calculate_negative_score(context)
                negative_scores.append(s_neg)

                if self.debug_semantic_scores:
                    print(
                        f"    [s_neg调试] 上下文对象={self._last_negative_debug_stats['context_objects']}, "
                        f"LLM阈值过滤={self._last_negative_debug_stats['llm_filtered']}, "
                        f"最终惩罚数={self._last_negative_debug_stats['final_penalties']}"
                    )

                if self.debug_llm_category_scores:
                    if len(self._last_negative_llm_details) == 0:
                        print("    [LLM-类别打分-负向] []")
                    else:
                        negative_line = ", ".join(
                            [
                                f"{d['name']}: llm={d['llm_score']:.3f}, conf={d['confidence']:.3f}, decay={d['distance_decay']:.3f}, kept={d['kept']}, penalty={d['penalty']:.3f}"
                                for d in self._last_negative_llm_details
                            ]
                        )
                        print(f"    [LLM-类别打分-负向] {negative_line}")
                
                # D. 信息增益
                u_info = self._calculate_information_gain(grid_map, frontier)
                info_gains.append(u_info)
                
                # E. 移动成本
                u_cost = self._calculate_movement_cost(frontier, agent_pos, max_distance)
                move_costs.append(u_cost)
                
                # 调试输出（仅记录各分量，最终得分将通过自适应权重计算）
                print(f"  前沿点{i}: s_pos={s_pos:.4f}, s_neg={s_neg:.4f}, u_info={u_info:.2f}, u_cost={u_cost:.2f}")

            if self.debug_llm_scoring:
                print(
                    f"[Policy-LLM-Debug] 本轮统计: 上下文对象总数={total_context_objects}, "
                    f"LLM调用次数={self._llm_api_calls_this_round}, "
                    f"缓存命中次数={self._llm_cache_hits_this_round}, 正向缓存大小={len(self.positive_semantic_cache)}, 负向缓存大小={len(self.negative_semantic_cache)}"
                )

            if self.debug_set_blocked:
                entered_names = sorted(self._positive_stage_categories_this_round)
                print(f"[s_pos调试] 本轮进入正向环节的类别: {entered_names}")
                
                entered_neg_names = sorted(self._negative_stage_categories_this_round)
                print(f"[s_neg调试] 本轮进入负向环节的类别: {entered_neg_names}")
            
            # 将分数列表转换为 numpy 数组，方便后续计算
            semantic_scores = np.array(semantic_scores)
            negative_scores = np.array(negative_scores)
            info_gains = np.array(info_gains)
            move_costs = np.array(move_costs)
            
            # 3. 自适应权重调整和综合分数计算
            lambda_val, gamma_val, delta_val = self._compute_adaptive_weights(semantic_scores)
            
            # 计算最终加权得分（按照文档3.4节新公式）
            # S_score = [λ*S_pos + (1-λ)*U_info] * (1-S_neg)^γ - δ*U_cost
            # 其中: λ 根据 S_max 自适应调整
            
            # 确保 negative_scores 在 [0, 1] 范围内
            negative_scores_clipped = np.clip(negative_scores, 0, 1)
            
            # 计算 (1 - S_neg)^γ
            repel_factor = np.power(1.0 - negative_scores_clipped, gamma_val)
            
            # 计算 λ*S_pos + (1-λ)*U_info
            semantic_information_blend = (
                lambda_val * semantic_scores + 
                (1.0 - lambda_val) * info_gains
            )
            
            # 最终得分: [λ*S_pos + (1-λ)*U_info] * (1-S_neg)^γ - δ*U_cost
            weighted_scores = (
                semantic_information_blend * repel_factor - 
                delta_val * move_costs
            )

            print(
                f"[Policy] 所有前沿点的最终加权得分: λ={lambda_val:.4f}, γ={gamma_val:.2f}, δ={delta_val:.2f}"
            )
            for i, score in enumerate(weighted_scores):
                print(
                    f"  前沿点{i}: S_pos={semantic_scores[i]:.4f}, S_neg={negative_scores[i]:.4f}, "
                    f"U_info={info_gains[i]:.2f}, U_cost={move_costs[i]:.2f}, "
                    f"最终得分={score:.4f}"
                )
            
            # 4. 选择最高分
            best_idx = np.argmax(weighted_scores)
            best_frontier = frontiers[best_idx]
            
            print(f"[Policy] ⭐ 选择前沿点 {best_idx} (得分{weighted_scores[best_idx]:.4f}) @ {best_frontier}")
            
            return best_frontier
