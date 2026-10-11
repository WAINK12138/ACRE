# utils/vlm_client.py
"""
VLM 客户端：调用 Qwen3.7-Plus 等多模态大模型，对 YOLO 检测结果进行二次验证。
主要用于减少挂画、镜面反射等 2D 干扰物的误判。
"""
import base64
import time
import cv2
import numpy as np
from openai import OpenAI
from typing import Optional, Tuple


class VLMClient:
    """调用 Qwen3.7-Plus 对检测框进行二次验证."""

    def __init__(self, api_key: str, base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                 model: str = "qwen3.7-plus", show_reasoning: bool = False):
        """
        功能：初始化 VLM 客户端。

        参数:
            api_key: 阿里云 DashScope API 密钥
            base_url: API 端点的基础 URL（阿里云百炼平台）
            model: 使用的模型名称（默认 qwen3.7-plus）
            show_reasoning: 是否打印VLM推理过程摘要
        """
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
        self.show_reasoning = show_reasoning
        self.total_time = 0.0
        self.call_count = 0

    def verify_detection(self, rgb_img: np.ndarray, box: np.ndarray, label: str, confidence: float,
                        depth_img: Optional[np.ndarray] = None,
                        fov_deg: float = 90.0,
                        img_w: int = 1280, img_h: int = 960) -> float:
        """
        功能：对 YOLO 检测框进行二次验证，让 VLM 直接输出该物体是当前类别的概率。

        输入:
            rgb_img: RGB 图像 (H, W, 3)
            box: 检测边界框 [x1, y1, x2, y2]
            label: 检测到的物体类别
            confidence: YOLO 原始置信度
            depth_img: 深度图 (H, W)，单位为米 (可选)
            fov_deg: 相机水平视场角（度）
            img_w, img_h: 图像尺寸

        输出:
            float: VLM 判断该框是真实 3D {label} 的概率 (0.0 ~ 1.0)
        """
        # 在整图上绘制标注框（红色矩形框）
        # 注意：输入的 rgb_img 是 RGB 格式，需要转为 BGR 才能用 OpenCV 正确处理颜色
        annotated_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 0, 255), 3)  # 绘制红色框（BGR 格式）
        
        # ── 计算3D几何尺寸（基于深度图） ──
        dist_m, real_w, real_h = 0.0, 0.0, 0.0
        if depth_img is not None and depth_img.shape[0] == rgb_img.shape[0] and depth_img.shape[1] == rgb_img.shape[1]:
            try:
                focal_px = (img_w / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
                depth_crop = depth_img[y1:y2, x1:x2].astype(np.float64)
                valid = (depth_crop > 0.1) & (depth_crop < 10.0)
                if np.sum(valid) > 5:
                    dist_m = float(np.median(depth_crop[valid]))
                    pix_size = dist_m / focal_px
                    real_w = (x2 - x1) * pix_size
                    real_h = (y2 - y1) * pix_size
            except Exception:
                pass

        # 添加文字标签
        label_text = f"{label}:{confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX #设置字体
        font_scale = 0.6 #字体缩放倍数
        thickness = 2 #文字线宽
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness) #计算文字尺寸
        
        # 确保文字框不超出图像上边界
        y_text = max(text_h + 5, y1)
        x_text = max(0, x1)

        cv2.rectangle(annotated_img,
                     (x_text, y_text - text_h - baseline - 5),
                     (x_text + text_w, y_text),
                     (0, 0, 255), -1)  # 红色背景（BGR 格式）

        # 绘制文字（白色）
        cv2.putText(annotated_img, label_text, (x_text, y_text - baseline),
                   font, font_scale, (255, 255, 255), thickness)

        # 将标注后的整图转为 base64（此时 annotated_img 已经是 BGR 格式）
        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # # 【调试】保存标注后的图像到文件，方便查看传给 VLM 的效果
        # debug_output_dir = "debug_vlm_images"
        # import os
        # os.makedirs(debug_output_dir, exist_ok=True)
        # timestamp = f"{label}_{confidence:.2f}".replace(".", "_")
        # debug_path = os.path.join(debug_output_dir, f"vlm_input_{timestamp}.jpg")
        # cv2.imwrite(debug_path, annotated_img)  # 保存 BGR 格式
        # print(f"[VLM 调试] 标注图像已保存到：{debug_path}")

        # 构建提示词：引导 VLM 先进行思维链推理，再输出概率
        prompt = f"""你现在是一个具身智能机器人的高级 3D 视觉裁判。
                我为你提供了一张机器人的第一视角图像，图中使用红色矩形框标出了一个被上游模型识别为"{label}"的区域（初始置信度：{confidence:.2f}）。

                注意：红框可能不完美贴合目标，并且上游检测器极易发生“外形相似物体的类别误判”。
                你的核心任务是进行【双重验证】：
                1. 细粒度语义验证：它到底是不是真正的 {label}？（还是长得像 {label} 的其他 3D 物体，如把茶几认成床，把垃圾桶认成马桶）（必须严格区分同类簇下的细分子类，例如绝不能把单人椅子 chair 宽容地认作沙发 sofa)。
                2. 物理验证：它是否是一个真实存在于 3D 空间、机器人可物理交互的实体？（还是海报、屏幕画面、镜面反射等 2D 干扰物）。

                请按以下 4 个步骤进行极度严谨的视觉剖析：

                **第一步：环境功能锚定（宏观合理性考察）与整体重构（破除红框限制！）**
                绝对不能死盯红框内部！你必须**以红框为中心锚点，强制向外延展视觉注意力**，观察这个被框局部所依附的【完整 3D 物理结构】全貌。
                看清整体后，结合它所处的房间宏观环境（如厨房、客厅、卧室、卫生间），评估在这个特定的房间功能区内，这个“完整物体”的出现是否符合居家常识？（例如：卫生间里通常不会有床，厨房里很少有大沙发）。如果环境极度违和，请保持最高级别的怀疑！

                **第二步：提出最强反例（反事实假设）**
                结合第一步的环境特征以及物体的外形轮廓，假设这个物体【绝对不是】 {label}，那么它最有可能是什么极易混淆的其他 3D 物体？（例如：客厅里的巨大平坦表面，最有可能是大茶几/大地毯，而不是床。
                【要求】：你必须优先考虑与 {label} 属于同一大类但细分功能不同的“近义家具/物品”（例如目标是沙发时，反例必须优先假设为普通椅子或长凳；【材质陷阱预警】：如果目标是床（bed），你的反例必须优先假设它是1. 垂直悬挂的窗帘/衣物；2. 放置在地面上的洗衣篮、编织篓、垃圾桶或大抱枕！）。【黑屏反光陷阱】：如果是 tv_monitor，墙上的黑色反光方块极易与【画框/窗户/镜子】混淆！

                **第三步：反例证伪（语义鉴伪核心！）**
                寻找决定性证据！它有什么专属特征，能够彻底排除你在第二步提出的反例，并确凿地证明它就是 {label}？（例如：看到了枕头和被子才能排除大茶几，确认是床）。如果在画面中找不到这种决定性证据，说明极大概率发生了类别误判！
                【视角防骗警告（侧面特权！）】：极其重要！请务必评估当前的观察视角！
                    1. 【沙发陷阱】：沙发的侧面在 2D 画面中极像单人椅子。绝不能仅凭狭窄的截面就降级为普通椅子！
                    2. 【电视熄屏与极简壁挂特权！】：如果是 tv_monitor，记住它在【未通电熄屏】时就是一个纯黑色的反光面板！
                        1.【破除电视柜/支架迷信】：现代壁挂电视极其轻薄，经常完全紧贴墙壁（无明显厚度/支架缝隙），且下方【经常没有电视柜】！【绝对禁止】因为没有电视柜或没有厚度就将其否决！
                        2.【纯黑反光豁免】：真正的画框/海报通常有色彩画面，极少是巨大的纯黑方块！只要这个墙挂物体呈现为【大面积的纯黑/深色平坦表面】（带些许反光或倒影），且处于合理的观看位置（如卧室/客厅墙面中央），必须直接豁免并强制还原为完整的 tv_monitor！绝不能仅因“无发光、无电视柜、无厚度”就将其误判为画框！
                    如果在综合空间脑补后仍找不到上述排他证据，才说明发生了混淆。
                【专用设备与比例防骗警告】：极其重要！你必须严格审视该物体的“长宽比例”、“底座机械结构”和“材质”。它是否具有超出该日常物品范畴的特殊结构？（例如：如果目标是椅子，但它具有极其狭长的靠背、钢铁机械底座或极具包裹性的结构，这说明它是“专业健身器材/电竞舱/汽车座椅”，绝对不能被宽容地降级归类为日常居家椅子！）任何具有显著“专用特殊功能”的变种，都必须予以否决！
                
                **第四步：3D 物理与 2D 假象排查**
                仔细排查它的物理与介质属性：
                1. 它是否有真实的物理厚度和景深感？是否在地面/支撑面上投射了阴影并符合重力？
                2. **【介质发光排查】**：外围是否有画框、电视/手机边框？如果是屏幕设备（如 tv_monitor），允许且正常存在【熄屏纯黑反光】状态，只要有边框或支架厚度即可证实其物理存在，不一定要发光。
                3. 【绝对物理尺度校验（最高优先级）】：系统已通过 3D 投影算出该可见局部的真实物理尺寸：距相机 {dist_m:.2f}m，可见宽 {real_w:.2f}m × 可见高 {real_h:.2f}m。
                    1. **【红框质量审查（第一顺位）】**：上游红框可能画错！你必须先评估红框是否完美贴合目标。如果红框**明显只框住了物体的一小部分（如电视的一条边、沙发的一个角）**，或者**包含了大量墙壁/背景**，你【不要】死板服从传入的数字！此时必须通过视觉脑补还原该物体的真实尺度。
                    2. **【破除近大远小错觉】**：只有在红框基本完美包裹物体时，才严格服从传入尺寸。如果目标是 sofa（多人沙发）或 bed，其标准的物理宽度必须大于 1.2m。如果红框贴合良好，且传入宽度小于 0.9m，必须无情定性为“单人沙发/椅子”，打 0.05 分！
                    3. **【截断与严重遮挡降权机制】**：如果物体被严重遮挡或只露出一角（如马桶水箱的陶瓷反光/按钮、沙发特有的布料纹理与缝线），必须强制定性为完整的 {label} 。**【但是！】由于你没有全局视野，必须保留高度怀疑，绝对禁止给高分！必须将分数压制在 0.40 ~ 0.69 之间，逼迫机器人走近探索！**如果是毫无特征的纯色边角，则定性为“不明边角”，打 0.05 分。
                   【空间几何与承载面检验】：如果目标是床（bed）或沙发等承载人体的家具，它必须具有宽大、平坦的水平表面。如果它的整体形状是圆柱体、圆弧隆起、或者是中空的容器，绝对不是床！
                   【单人沙发与视角防骗警告】：极其重要！真正的目标 sofa 宽深比必须大于2：1。
                    1. 如果是【全局正面视角】：若正面宽度仅容单人，定性为单人沙发并打 0.05 分！
                    2. 如果是【侧面视角】（极易误判！）：如果传入的真实物理宽度较小，但画面显示它是向深度方向延伸的长条形，或者是被画面边缘截断的局部，必须触发豁免，倾向于认为是 sofa。
                    3. **【局部截断降权特权】**：如果你发现画面只拍到了沙发的一角/侧翼，但整体有向外延展的趋势。**【第一法则】绝对禁止将其误命名为“单人沙发”！局部≠单人！必须定性为 sofa。** **【第二法则】致命惩罚！由于只看一角无法彻底排除它是单人沙发的风险，为了防止智能体过早判定导致导航失败，【绝对禁止】打出 0.70 以上的高分！你必须将置信度死死压在 0.40 ~ 0.69 之间！**
                   【植物形态防误杀声明】：极其重要！如果目标是 plant，室内植物形态包含巨大的物理方差！它不仅包括地面上的大型盆栽，同样也包含**【放置在桌面/柜台上的小型花瓶绿植、插花、多肉等装饰性植物摆件】**。只要该物体表面包含明显的植物生物学特征（绿叶、枝干、花朵），哪怕它是小型的室内装饰品或仿真花，也必须【强制归类为 plant】！绝不能因为它的体积小、装在花瓶里或具有装饰性，就将其误判为非植物的“纯工艺摆件”！
                    
                根据以上 4 步的发现，严格参考以下标尺确定最终概率：
                - 0.90 ~ 1.00：【双重通过】环境合理，完美证伪了反例，且具有真实的 3D 厚度、阴影和物理支撑。
                - 0.70 ~ 0.89：大概率是真实的 {label}，但可能受限于光线暗、距离远或轻微遮挡导致略有模糊。
                - 0.40 ~ 0.69：【局部防骗/模棱两可区间】**！如果你**只看到了物体的局部/一角（如沙发扶手、一半的床）**，虽然定性为目标，但由于缺乏全局视野，存在致命的误判风险（如单人沙发伪装成大沙发），**必须把分数卡在这个区间，逼迫智能体继续走近探索！**
                - 0.10 ~ 0.39：大概率是 2D 假象（如海报/屏幕里的 {label}）。
                - 0.00 ~ 0.09：【绝对拦截】存在三种情况之一：1. 无法证伪第二步的反例，或环境极度违和，确认发生了【类别完全错误】；2. 它绝对是 2D 假象；3. 【严打专用变种/子类混淆】：它虽然在字面上包含该类别（如健身椅、按摩椅、医疗床、单人沙发），但由于其具有极其特殊的机械结构或专用功能，【绝对不是】日常标准的居家 {label}！此时必须无情打 0 分！

                【强制锁分协议（跨类别无情打击）】：极其重要！
                 1. 你的评分系统必须与你的“最终定性”严格绑定！检查你的“最终定性”结果，如果这个结果【不是】我们要找的 {label}（例如：你要找 bed或sofa，但你定性为单人沙发、纸箱或茶几），你的最终评分【必须直接写 0.05】！绝不允许因为“材质相似”或“长得像”就给出 0.10 以上的同情分或模棱两可分！错就是错，必须打 0 分！
                 2. 【单人沙发剥夺条款】：在严格的室内导航语义中，【单人沙发】绝对不属于【sofa】！ 如果你要找的是 sofa，只要你的“最终定性”结果是“单人沙发”，哪怕材质和外形再像，你也【必须强制输出 0.05 分】！绝不允许因为“它也算一种沙发”而给出 0.10 以上的分数！错就是错！
                 
                【输出要求】
                为了将导航延迟压至最低，同时强制你进行物理逻辑推演，你必须使用“极简电报体”输出，总字数【禁止超过 50 字】！
                请严格按照以下 3 行的格式输出，禁止输出多余的换行或废话：
                核心形体观察：[仅用10个字描述最显著特征与尺寸判断，【禁止超过 10 字】！]
                最终定性：[禁止解释！只能输出一个名词。示例：{label} 或 实际识别名称]
                最终评分：[介于0.0到1.0的纯数字]"""

        try:
            _t_req = time.time()
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                max_tokens=100,
                temperature=0.1
            )
            _t_elapsed = time.time() - _t_req
            self.total_time += _t_elapsed
            self.call_count += 1

            raw = response.choices[0].message.content.strip()
            # 优先提取"最终评分："后的数值（兼容中英文冒号）
            import re
            score_match = re.search(r'最终评分[：:]\s*([-+]?\d*\.?\d+)', raw)
            if score_match:
                prob = float(score_match.group(1))
            else:
                # 回退：取最后一个浮点数
                all_nums = re.findall(r'[-+]?\d*\.?\d+', raw)
                if all_nums:
                    prob = float(all_nums[-1])
                else:
                    print(f"[VLM] 无法解析概率，保持原置信度: {raw[:100]}")
                    return confidence

            prob = max(0.0, min(1.0, prob))  # 钳制到 [0, 1]
            if self.show_reasoning:
                preview = raw[:5000].replace('\n', ' ')
                print(f"[VLM] {label} → VLM 概率: {prob:.3f} | 耗时: {_t_elapsed:.1f}s | 推理摘要: {preview}...")
            return prob

        except Exception as e:
            print(f"[VLM] 验证异常: {e}，保持原置信度")
            return confidence
