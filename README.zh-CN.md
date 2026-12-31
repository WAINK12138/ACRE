<p align="center">
  <a href="./README.md">English</a> · <a href="./README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<h1 align="center">ACRE</h1>

<p align="center">
  <strong>视觉语言模型辅助的零样本目标导航<br>基于自适应上下文推理的探索方法</strong>
</p>

<p align="center">
  Guangyu Chen<sup>1</sup> · Yuanzhi Ni<sup>1,*</sup> · Ruizhe Ye<sup>2</sup> · Zhenshu Zhu<sup>3</sup><br>
  <sup>1</sup> 江南大学 · <sup>2</sup> 温州科技职业学院 · <sup>3</sup> 江苏金陵智造研究院<br>
  <sup>*</sup> 通讯作者
</p>

<p align="center">
  <a href="#方法">方法</a> · <a href="#主要结果">主要结果</a> · <a href="#消融实验">消融实验</a> · <a href="#运行-acre">运行 ACRE</a> · <a href="#引用">引用</a>
</p>

**ACRE** 让智能体在陌生环境中寻找指定类别的物体，无需针对该场景或目标类别进行专门训练。智能体根据第一人称 RGB-D 图像和自身位姿在线建图，用视觉语言模型（VLM）复核疑似目标，并借助大语言模型（LLM）提供的场景常识判断下一步去哪里找。

在零样本目标导航任务中，ACRE 在 **HM3Dv1 上的成功率为 58.6%**，在 **HM3Dv2 上为 70.0%**。

![智能体寻找马桶的过程。左侧是第一人称视角，中间的蓝线标出移动路径，右侧展示各决策点的推理过程。](docs/assets/exploration.jpg)

*图 1 · 寻找马桶。* 走廊里缺少线索，智能体优先探索附近的未知区域。看到厨房电器后，它判断这里不太可能有马桶，转向其他区域。疑似目标进入视野后，智能体先用 VLM 复核，再向目标靠近。

## 方法

![ACRE 根据 RGB-D 图像和位姿构建语义地图，选择目标物体或探索前沿点，再规划下一步动作。](docs/assets/framework.png)

*图 2 · ACRE 导航流程。* 每次移动都会带来新的观察视角，智能体据此增强或修正先前的判断。

1. **复核检测结果，更新语义地图。** LLM 根据目标类别列出两类物体，一类提示目标可能就在附近，另一类提示当前区域不太可能出现目标。YOLO11 负责闭集检测，YOLO-World 负责开放词汇检测，FastSAM 提取实例掩码。ACRE 融合检测器置信度与 VLM 的复核结果，再通过贝叶斯对数几率更新，将多个视角的观测累积到二维语义地图中。 [感知](core/perception.py) · [建图](core/mapping.py) · [时序融合](utils/l3mvn_mapping.py)
2. **选择下一处探索区域。** 已探索区域与未知区域之间可通行的边界称为“前沿”。线索不足时，智能体优先选择能揭示更多未知空间的前沿点。随着正向线索增强，与目标相关的物体在评分中占据更大权重。负向线索和移动成本都会降低候选点的得分。 [探索策略](core/policy.py)
3. **规划通往目标的路径。** 当目标区域的置信度和面积都达到阈值时，智能体从探索切换到接近目标。它先用广度优先搜索找到目标附近的可达点，再用快速行进法（FMM）规划路径。若后续观测使目标区域不再满足阈值条件，智能体就恢复探索。 [局部导航](core/navigation.py) · [FMM 规划器](utils/fmm_planner.py)

## 主要结果

论文在 Habitat 仿真器中评测了六类目标，分别是椅子、沙发、床、马桶、电视或显示器、植物。**HM3Dv1 验证集包含 20 个场景、2,000 个回合**，**HM3Dv2 验证集包含 36 个场景、1,000 个回合**。

**SR** 是成功回合占总回合的比例。**SPL** 在成功率的基础上，按最短路径与实际行走路径的长度比衡量导航效率。各表数值均以百分比表示，越高越好。“—”表示论文未报告该项结果。

| 方法 | HM3Dv1 SR ↑ | HM3Dv1 SPL ↑ | HM3Dv2 SR ↑ | HM3Dv2 SPL ↑ |
|:---|---:|---:|---:|---:|
| SemExp | 37.9 | 18.8 | — | — |
| ZSON | 25.5 | 12.6 | — | — |
| CoW | 32.0 | 18.1 | — | — |
| ESC | 39.2 | 22.3 | — | — |
| L3MVN | 50.4 | 23.1 | 36.3 | 15.7 |
| OpenFMNav | 54.9 | 24.4 | — | — |
| VLFM | 50.9 | 23.6 | 56.9 | 27.5 |
| InstructNav | — | — | 58.0 | 20.9 |
| SG-Nav | 54.0 | 24.9 | 49.6 | 25.5 |
| **ACRE** | **58.6** | **25.5** | **70.0** | **28.8** |

*表 II · 导航性能对比。* 在 HM3Dv2 上，InstructNav 和 VLFM 分别是表中成功率和 SPL 最高的基线。ACRE 在这两项指标上分别领先 **12.0 个百分点**和 **1.3 个百分点**。

## 消融实验

**多视角观测能带来多大帮助？** 在 HM3Dv2 上，去掉时序融合后，成功率从 70.0% 降至 58.2%。仅保留历史最高置信度可以挽回部分损失，但一次高置信度的误检就可能长期留在地图中。

<details>
<summary>表 III · HM3Dv1 和 HM3Dv2 上的检测与建图消融实验</summary>

| 方案 | HM3Dv1 SR ↑ | HM3Dv1 SPL ↑ | HM3Dv2 SR ↑ | HM3Dv2 SPL ↑ |
|:---|---:|---:|---:|---:|
| 去掉 VLM 复核 | 50.8 | 20.9 | 65.6 | 26.1 |
| 去掉 VLM 并提高检测阈值 | 53.7 | 21.6 | 66.6 | 26.4 |
| 仅保留历史最高置信度 | 55.1 | 22.3 | 68.1 | 26.2 |
| 去掉时序融合 | 41.9 | 18.5 | 58.2 | 20.6 |
| **ACRE** | **58.6** | **25.5** | **70.0** | **28.8** |

</details>

**什么时候应该更依赖语义线索？** 在 HM3Dv2 上，语义和几何信息各占一半权重时，成功率为 68.1%。根据线索强弱动态调整权重后，成功率达到 70.0%。若去掉负向语义惩罚，成功率降至 69.3%。

<details>
<summary>表 IV · HM3Dv2 上的探索策略消融实验</summary>

| 方案 | SR ↑ | SPL ↑ | Soft SPL ↑ |
|:---|---:|---:|---:|
| 仅使用几何信息 | 66.8 | 27.4 | 31.3 |
| 仅使用语义信息 | 65.9 | 27.3 | 30.7 |
| 固定权重（λ = 0.5） | 68.1 | 27.9 | 31.4 |
| 去掉负向语义惩罚 | 69.3 | 28.2 | 31.6 |
| **ACRE** | **70.0** | **28.8** | **32.1** |

Soft SPL 还会考虑未成功回合中智能体向目标靠近的程度。

</details>

## 运行 ACRE

以下命令以 Python 3.9、[Habitat-Lab](https://github.com/facebookresearch/habitat-lab) 和 [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3、支持 CUDA 的 PyTorch 为基础。请先准备版本匹配的 HM3D 场景和 ObjectNav 验证集，然后在仓库根目录安装其余依赖并创建本地配置。

```bash
python -m pip install "numpy<2" "opencv-python<4.12" ultralytics openai \
  numpy-quaternion scikit-fmm scikit-image pyyaml "imageio[ffmpeg]"
mkdir -p models
cp -n config.example.yaml config.yaml
```

1. 将 `simulator.scene_dataset_root` 设为 Habitat-Lab 根目录或场景数据集目录，将 `task.dataset_path` 指向对应的 `val.json.gz`。
2. 把 `yolo11x.pt` 和 `FastSAM-x.pt` 放进 `models/`。使用开放词汇检测时，还需准备 `yolov8x-worldv2.pt`。权重路径可在 `mapping` 下调整。
3. 在本地 `config.yaml` 中填写 `llm.api_key` 和 `vlm.api_key`。VLM 密钥留空会跳过复核。请勿将密钥提交到仓库。

在 `config.yaml` 中选好运行模式后，执行 `python main.py`。

- **单回合演示** · 保持 `task.evaluation_mode` 为 `false`，用 `task.episode_index` 指定回合。视频和最终语义地图保存在 `output/`。
- **批量评测** · 将 `task.evaluation_mode` 设为 `true`，用 `task.evaluation_episodes` 指定回合数（`0` 表示运行当前数据集的全部回合）。程序会关闭可视化，汇总指标以 `[RESULT_JSON]` 标记输出。

<details>
<summary>论文实验设置与示例配置的差异</summary>

论文使用 DeepSeek-R1 和 Qwen3-VL-Flash，[示例配置](config.example.yaml) 中的 LLM 为 `deepseek-v4-flash`。以下参数也与论文表 I 有所不同。

| 配置项 | 论文 | 示例配置 |
|:---|---:|---:|
| `mapping.detection_conf_threshold` | 0.2 | 0.1 |
| `policy.frontier_context_radius_m` | 1.0 | 3.0 |
| `policy.semantic_context_confidence_threshold` | 0.5 | 0 |
| `policy.lambda_min` | 0.2 | 0 |
| `policy.lambda_max` | 0.8 | 1 |
| `policy.lambda_threshold` | 0.5 | 0.8 |
| `policy.delta_cost_weight` | 0.1 | 0.05 |

</details>

## 引用

```bibtex
@misc{chen_acre,
  title  = {{ACRE}: Adaptive Contextual Reasoning for Exploration in {VLM}-Assisted Zero-Shot Object Navigation},
  author = {Chen, Guangyu and Ni, Yuanzhi and Ye, Ruizhe and Zhu, Zhenshu},
  url    = {https://github.com/WAINK12138/ACRE}
}
```
