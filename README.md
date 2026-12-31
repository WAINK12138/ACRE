<p align="center">
  <a href="#english"><strong>English</strong></a> &nbsp;·&nbsp; <a href="#简体中文"><strong>简体中文</strong></a>
</p>

<div align="center">
  <img src="docs/assets/acre.svg" width="164" alt="ACRE">
  <h1>Adaptive Contextual Reasoning for Exploration in<br>VLM-Assisted Zero-Shot Object Navigation</h1>
  <strong>IEEE International Conference on Unmanned Systems (ICUS 2026)</strong>
  <p>
    Guangyu Chen<sup>1</sup> · Yuanzhi Ni<sup>1,†</sup> · Ruizhe Ye<sup>2</sup> · Zhenshu Zhu<sup>3</sup><br>
    <sup>1</sup> Jiangnan University · <sup>2</sup> Wenzhou Vocational College of Science and Technology<br>
    <sup>3</sup> Jiangsu Jinling Institute of Intelligent Manufacturing · <sup>†</sup> Corresponding author
  </p>
  <a href="https://ieeexplore.ieee.org/abstract/document/11801302"><img src="https://img.shields.io/badge/Paper-IEEE-2f80ed?style=flat-square" alt="Paper IEEE"></a>
  <a href="https://waink12138.github.io/ACRE/"><img src="https://img.shields.io/badge/Project%20Page-ACRE-55b332?style=flat-square" alt="Project Page ACRE"></a>
</div>

<p align="center">
  <a href="https://waink12138.github.io/ACRE/#demo"><img src="docs/assets/preview.webp" width="840" alt="ACRE searches for a toilet in Habitat. The agent's view and online semantic map update together."></a><br>
  <a href="https://waink12138.github.io/ACRE/#demo">Watch the full demo</a> · <a href="https://waink12138.github.io/ACRE/zh.html#demo">观看完整演示</a>
</p>

## English

This repository implements **ACRE** for zero-shot object navigation in Habitat. ACRE checks target detections with a vision-language model and uses nearby objects to decide where to explore next.

[IEEE paper](https://ieeexplore.ieee.org/abstract/document/11801302) · [Project page](https://waink12138.github.io/ACRE/) · [Citation](#citation)

### Installation

Use Python 3.9, CUDA-enabled PyTorch, [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3 and [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) 0.3.3. From the repository root, install the remaining packages and create your local configuration.

```bash
python -m pip install "numpy<2" "opencv-python<4.12" ultralytics openai \
  numpy-quaternion scikit-fmm scikit-image pyyaml "imageio[ffmpeg]"
mkdir -p models
cp -n config.example.yaml config.yaml
```

### Data and models

- **Habitat** · Prepare [HM3D scenes](https://matterport.com/habitat-matterport-3d-research-dataset) and the matching [ObjectNav validation episodes](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md). In `config.yaml`, set `simulator.scene_dataset_root` to your Habitat-Lab root and `task.dataset_path` to the split's `val.json.gz`.
- **Weights** · Place `yolo11x.pt` and `FastSAM-x.pt` in `models/`. Add `yolov8x-worldv2.pt` for open-vocabulary detection. You can change the paths in the [configuration](config.example.yaml).
- **Model access** · Set `llm.api_key` and `vlm.api_key` locally. Leaving the VLM key blank disables verification. Keep API keys out of Git.

### Run

```bash
python main.py
```

- **One episode** · Set `task.evaluation_mode` to `false` and choose `task.episode_index`. The video and final semantic map are saved in `output/`.
- **Evaluation** · Set `task.evaluation_mode` to `true` and `task.evaluation_episodes` to the number of episodes (`0` for the entire split). Look for `[RESULT_JSON]` in the console. See [experiment settings](https://waink12138.github.io/ACRE/#settings) for differences from the paper.

## 简体中文

本仓库提供 **ACRE** 在 Habitat 中的零样本目标导航实现。智能体用视觉语言模型复核疑似目标，再根据周围物体提供的线索决定下一步去哪里探索。

[IEEE 论文](https://ieeexplore.ieee.org/abstract/document/11801302) · [中文项目主页](https://waink12138.github.io/ACRE/zh.html) · [论文引用](#citation)

### 安装环境

准备 Python 3.9、支持 CUDA 的 PyTorch、[Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3 和 [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) 0.3.3。在仓库根目录安装其余依赖并创建本地配置。

```bash
python -m pip install "numpy<2" "opencv-python<4.12" ultralytics openai \
  numpy-quaternion scikit-fmm scikit-image pyyaml "imageio[ffmpeg]"
mkdir -p models
cp -n config.example.yaml config.yaml
```

### 数据与模型

- **数据集** · 准备 [HM3D 场景](https://matterport.com/habitat-matterport-3d-research-dataset)和对应版本的 [ObjectNav 验证集](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md)。在 `config.yaml` 中，将 `simulator.scene_dataset_root` 设为 Habitat-Lab 根目录，将 `task.dataset_path` 指向验证集的 `val.json.gz`。
- **模型权重** · 将 `yolo11x.pt` 和 `FastSAM-x.pt` 放入 `models/`。使用开放词汇检测时，再放入 `yolov8x-worldv2.pt`。权重路径可在[配置文件](config.example.yaml)中修改。
- **模型服务** · 在本地填写 `llm.api_key` 和 `vlm.api_key`。VLM 密钥留空会跳过复核。请勿将密钥提交到 Git。

### 运行

```bash
python main.py
```

- **单回合演示** · 将 `task.evaluation_mode` 设为 `false`，用 `task.episode_index` 选择回合。视频和最终语义地图会保存在 `output/`。
- **批量评测** · 将 `task.evaluation_mode` 设为 `true`，用 `task.evaluation_episodes` 指定回合数（`0` 表示全部）。在终端查看 `[RESULT_JSON]` 汇总指标。示例配置与论文的差异见[实验设置](https://waink12138.github.io/ACRE/zh.html#settings)。

## Citation

```bibtex
@inproceedings{chen2026acre,
  author    = {Chen, Guangyu and Ni, Yuanzhi and Ye, Ruizhe and Zhu, Zhenshu},
  title     = {{ACRE}: Adaptive Contextual Reasoning for Exploration in {VLM}-Assisted Zero-Shot Object Navigation},
  booktitle = {2026 IEEE International Conference on Unmanned Systems (ICUS)},
  year      = {2026},
  pages     = {1313--1318},
  doi       = {10.1109/ICUS70319.2026.11801302},
  url       = {https://ieeexplore.ieee.org/abstract/document/11801302}
}
```

[English](#english) · [简体中文](#简体中文)
