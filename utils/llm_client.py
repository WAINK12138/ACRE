# utils/llm_client.py
"""
LLM客户端：调用Deepseek等大语言模型，根据目标类别生成正向和负向提示词。
用于开放词汇目标检测器（YOLO-World）的Prompt设置。
"""
import json
import re
import openai
from typing import Tuple, List


# HM3D ObjectNav 任务的 6 个目标类别
OBJECT_NAV_CATEGORIES = ["chair", "tv_monitor", "bed", "plant", "sofa", "toilet"]


class LLMClient:
    """调用LLM API生成用于开放词汇目标检测的正向和负向提示词。"""
    
    def __init__(self, config, api_key: str, base_url: str = "https://api.deepseek.com", model: str = "deepseek-reasoner"):
        """
        功能：初始化LLM客户端。

        参数:
            config: 配置字典
            api_key: LLM服务的API密钥
            base_url: API端点的基础URL
            model: 使用的模型名称（默认deepseek-reasoner，支持思维链推理）
        """
        self.cfg = config
        self.num_positive = config.get('num_positive_prompts', 5)
        self.num_negative = config.get('num_negative_prompts', 5)
        self.show_reasoning = config.get('show_reasoning', False)
        
        # ── YOLO-World 开放词汇提示词 ──
        self.YOLOWORLD_PROMPT = (
            "你是一个精通室内环境空间常识和机器视觉的专家认知引擎。\n"
            "当前任务：机器人正在未知的室内环境中执行零样本目标导航任务（Zero-Shot Object Navigation），当前寻找的目标物体类别是：【{goal_category}】。\n"
            "视觉感知器：当前使用开放词汇检测器（YOLO-World），可以识别任意开放世界中的物体类别。\n\n"
            "为了辅助检测器进行高精度的语义建图，请基于空间共现概率和物理常识，推理并生成以下两个物体类别列表（仅限简短的英文名词）：\n\n"
            "1. 正向引导列表 (positive)：\n"
            "   - 定义：在真实的家庭环境中，极大概率与【{goal_category}】在同一房间共现的伴生大型家具，或者经常作为其『支撑面/放置台』的物体（例如找杯子时，桌子或柜子就是正向引导物）。\n"
            f"   - 要求：精选 {self.num_positive} 个截然不同的基础名词（严禁使用目标物体的同义词）。\n\n"
            "2. 负向排斥列表 (negative)：\n"
            "   - 定义：一旦检测到，意味着机器人大概率走错房间，或者产生了视觉误判。严格从以下两个维度提取：\n"
            "     a) 空间互斥物：明确属于其他无关房间的标志性大型家具（如寻找床时，马桶或微波炉就是强排斥物）。\n"
            "     b) 视觉伪装物：极易在第一视角引发 2D 幽灵误判的介质物体（必须使用最基础的名词，如 poster, mirror, television, monitor, screen, painting 等）。\n"
            f"   - 要求：综合以上两个维度，精选 {self.num_negative} 个截然不同的基础名词。\n\n"
            "【强制全局类别分配约束】\n"
            "本次任务的核心评测库包含以下 6 个类别：\n"
            f"[{', '.join(OBJECT_NAV_CATEGORIES)}]\n"
            "你必须将该库中【除了目标 {goal_category} 之外的其余 5 个类别】，根据空间常识，全部合理地分配到 positive 或 negative 列表中。目标本身请勿重复添加。\n\n"
            "【绝对格式约束】\n"
            "- 所有输出物体必须是简短、常见的英文单词（最多不超过两个单词），绝对禁止输出长句、解释性词组（例如：使用 'poster' 而不是 'poster on the wall'）。\n"
            "- 必须且只能输出严格的纯 JSON 格式，严禁包含任何 Markdown 标记（如 ```json）、前缀或后缀文本。\n"
            "- 为了保证推理质量，你必须将你的逐步思考过程（Chain-of-Thought）作为 JSON 中的 \"reasoning\" 字段输出。分析内容需精简在 100 字以内，依次分析：共现路标、视觉易混淆媒介、空间互斥家具。\n\n"
            "【输出格式模板】\n"
            "{{\n"
            "  \"reasoning\": \"逐步推理过程文本...\",\n"
            "  \"positive\": [\"desk\", \"chair\", \"cabinet\"],\n"
            "  \"negative\": [\"toilet\", \"poster\", \"mirror\"]\n"
            "}}"
        )

        # ── YOLO11 闭集提示词（只从 COCO 80 类中选取）──
        from utils.coco_labels import COCO_CLASSES
        coco_list_str = ", ".join(COCO_CLASSES)
        self.YOLO11_PROMPT = (
            "你是一个精通室内环境空间常识和机器视觉的专家认知引擎。\n"
            "当前任务：机器人正在未知的室内环境中执行目标导航任务（Object Navigation），当前寻找的目标物体类别是：【{goal_category}】。\n"
            "视觉感知器：当前使用闭集检测器（YOLO11）。\n\n"
            "【词汇来源最高铁律】（非常重要，直接关系到后端解析系统是否崩溃）：\n"
            "由于后端代码会专门拦截并匹配任务特定的 6 个核心类别，你的输出词汇必须严格遵循以下『混合词库规则』：\n\n"
            "规则1. 必须包含的 5 个原始核心类别：\n"
            f"本次核心评测库为：[{', '.join(OBJECT_NAV_CATEGORIES)}]。\n"
            "你必须将该库中【除了目标 {goal_category} 之外的其余 5 个类别】全部分配到 positive 或 negative 列表中。并且【必须严格使用这里的原始拼写】（例如：必须输出 'plant', 'tv_monitor', 'sofa'）。\n\n"
            "规则2. 绝对禁用的 COCO 冲突别名：\n"
            "为了防止后端字典匹配发生死锁，你【绝对禁止】输出上述核心类别在 COCO 中的同义词！即：任何情况下都严禁在输出的列表中包含 'tv', 'potted plant', 'couch' 这三个词！\n\n"
            "规则3. 补充词汇的 COCO 80 白名单限制：\n"
            "除了遵守规则1必须保留的 5 个核心原始词汇外，你挑选的【其他所有引导或排斥物体】（如桌子、微波炉等），必须 100% 严格从以下【可用 COCO 80 类别白名单】中提取，绝不能自己发明词汇：\n"
            f"[{coco_list_str}]\n\n"
            "--------------------------------------------------\n"
            "请基于以上铁律，生成以下两个列表：\n\n"
            "1. 正向引导列表 (positive):\n"
            "   - 定义：在真实家庭环境中，与【{goal_category}】共现概率最高、或经常作为其支撑面/伴生家具的物体。\n"
            f"   - 要求：精选 {self.num_positive} 个截然不同的类别名。如果最理想的物体不在白名单中，请选择 COCO 白名单内的合理平替词（例如用 dining table 代替书桌）。\n\n"
            "2. 负向排斥列表 (negative):\n"
            "   - 定义：一旦检测到，意味着机器人大概率找错房间或产生视觉误判。严格挑选以下两类物体：\n"
            "     a) 视觉易混淆物：外形或结构容易与目标产生 2D 视觉误判的物体。\n"
            "     b) 空间强排斥物：明确属于其他不同功能房间的标志性物体（如找床时，toilet 或 microwave 是强排斥物）。\n"
            f"   - 要求：综合以上两个维度，精选 {self.num_negative} 个截然不同的类别名。\n\n"
            "【绝对格式约束】\n"
            "- 必须且只能输出严格的纯 JSON 格式，严禁包含任何 Markdown 标记（如 ```json）、前缀或后缀文本。\n"
            "- 为了保证推理质量，你必须将针对上述 3 条选词规则的思考过程（Chain-of-Thought）作为 JSON 中的 \"reasoning\" 字段输出。分析内容控制在 100 字以内。\n\n"
            "【输出格式模板示例】\n"
            "{{\n"
            "  \"reasoning\": \"遵守铁律保留了剩余的5个原始核心类(sofa, tv_monitor等)，避开了tv和couch等禁用词，其余补充的词汇(如 dining table, microwave)均安全取自COCO白名单...\",\n"
            "  \"positive\": [\"dining table\", \"sofa\", \"plant\"],\n"
            "  \"negative\": [\"toilet\", \"bed\", \"tv_monitor\", \"microwave\"]\n"
            "}}"
        )
        
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
        self._is_reasoner = "reasoner" in model  # 判断是否为思维链模型

    def _build_messages(self, goal_category: str, coco_only: bool = False) -> list:
        """
        功能：根据检测器类型选择对应的系统提示词，并构建消息列表。   
        输入：
            goal_category: 目标类别字符串
            coco_only: True 时选用 YOLO11 闭集提示词（COCO 80 类），False 时选用 YOLO-World 开放词汇提示词   
        输出：适用于API调用的消息列表
        """
        # 根据检测器类型选择对应的提示词，并将 {goal_category} 占位符替换为实际类别
        if coco_only:
            system_prompt = self.YOLO11_PROMPT.replace("{goal_category}", goal_category)
        else:
            system_prompt = self.YOLOWORLD_PROMPT.replace("{goal_category}", goal_category)

        # 对于reasoner模型，将系统提示词合并到用户消息中；对于chat模型，保持system和user分开
        if self._is_reasoner:
            # deepseek-reasoner不支持system角色，合并到user消息
            return [{"role": "user", "content": system_prompt}]
        else:
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "请输出JSON格式的结果。"}
            ]

    def _extract_json(self, text: str) -> dict:
        """
        功能：从LLM回复中提取JSON对象（reasoner模型可能在文本中混合其他内容）。     
        输入：LLM返回的原始文本     
        输出：字典，解析为json
        """
        # 先尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # 尝试从```json ... ```代码块中提取
        match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        # 尝试提取第一个 { ... } 块
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"无法从LLM回复中提取JSON: {text[:200]}")

    def generate_prompts(self, goal_category: str, max_retries: int = 3, coco_only: bool = False) -> Tuple[List[str], List[str]]:
        """
        功能：调用Deepseek生成目标类别的正向和负向提示词。
        支持deepseek-chat（直接问答）和deepseek-reasoner（思维链推理）两种模型。

        输入：
            goal_category: 目标物体类别
            max_retries: 失败时的最大重试次数，总重试次数为 max_retries
            coco_only: True 则在 LLM 提示词中添加 COCO80 闭集约束（只在 COCO 80 类中生成提示词）

        输出：
            ([正向提示词列表], [负向提示词列表])
        """
        # 构建消息列表（根据模型类型自动调整格式）
        messages = self._build_messages(goal_category, coco_only)

        # 尝试调用API，失败则重试，最多重试max_retries次
        for attempt in range(max_retries):
            try:
                # 根据模型类型设置不同的API参数
                # reasoner模型的max_tokens包含推理+回答的总token数，需要设大
                api_kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": 8192 ,
                }
                if not self._is_reasoner:
                    # deepseek-chat 需要进行思维链推理，不设 response_format 约束
                    api_kwargs["temperature"] = 0.3

                response = self.client.chat.completions.create(**api_kwargs) # 调用API生成提示词

                message = response.choices[0].message # 获取回复消息对象

                # 打印思维链推理过程（仅reasoner模型）
                reasoning = getattr(message, 'reasoning_content', None) or ""
                if self._is_reasoner and reasoning and self.show_reasoning:
                    print(f"[LLM] 思维链推理过程:\n{reasoning}")

                # 优先从content提取JSON；若content为空则从reasoning_content中提取
                content = (message.content or "").strip()
                if content:
                    result = self._extract_json(content)
                elif reasoning:
                    print("[LLM] content为空，尝试从思维链推理过程中提取JSON...")
                    result = self._extract_json(reasoning)
                else:
                    raise ValueError("LLM返回的content和reasoning_content均为空")

                positive = result.get("positive", [])
                negative = result.get("negative", [])

                # 校验返回格式
                if not isinstance(positive, list) or not isinstance(negative, list):
                    raise ValueError("LLM返回格式异常，期望列表类型")

                # 确保目标类别本身在正向列表的第一位
                goal_lower = goal_category.lower()
                positive = [p for p in positive if isinstance(p, str)]
                if not any(p.lower() == goal_lower for p in positive):
                    positive.insert(0, goal_category)

                # 去除负向列表中与正向列表重叠的项
                pos_set = {p.lower() for p in positive}
                negative = [n for n in negative if isinstance(n, str) and n.lower() not in pos_set]

                # 校验：正负列表都不能为空
                if not positive:
                    raise ValueError("LLM返回的正向提示词列表为空")
                if not negative:
                    raise ValueError("LLM返回的负向提示词列表为空")

                # 确保 6 个 ObjectNav 类别均被覆盖（目标类别只出现在正向第一位，不重复添加）
                pos_lower = {p.lower() for p in positive}
                neg_lower = {n.lower() for n in negative}
                goal_lower = goal_category.lower()
                for cat in OBJECT_NAV_CATEGORIES:
                    if cat == goal_lower:
                        continue  # 目标类别已由上方逻辑确保在正向第一位
                    if cat not in pos_lower and cat not in neg_lower:
                        # 未出现的非目标类别默认加入正向（作为共现路标）
                        positive.append(cat)

                return positive, negative

            except Exception as e:
                print(f"[LLM] 第{attempt + 1}/{max_retries}次尝试失败：{e}")
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"LLM 生成'{goal_category}'的提示词全部失败（共{max_retries}次）。"
                        f"最后一次错误: {e}"
                    )
