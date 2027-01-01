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
  <a href="https://ieeexplore.ieee.org/abstract/document/11801302"><img src="https://img.shields.io/badge/Paper-IEEE-blue" alt="Paper IEEE"></a>
  <a href="https://waink12138.github.io/ACRE/"><img src="https://img.shields.io/badge/Project_Page-ACRE-green" alt="Project Page ACRE"></a>
</div>

<p align="center">
  <a href="https://waink12138.github.io/ACRE/#demo"><img src="docs/assets/preview.webp" width="840" alt="ACRE searches for a toilet in Habitat. The agent's view and online semantic map update together."></a><br>
  <a href="https://waink12138.github.io/ACRE/#demo">Watch the full demo</a> · <a href="https://waink12138.github.io/ACRE/zh.html#demo">观看完整演示</a>
</p>

## English

**ACRE** uses RGB-D observations, semantic mapping and vision-language verification to find objects in unfamiliar indoor environments. See the [project page](https://waink12138.github.io/ACRE/) for videos and results.

### Installation

We ran the **paper experiments** in Habitat on an Intel Core Ultra 7 265K CPU and an NVIDIA GeForce RTX 5070 Ti GPU.

We recommend an **NVIDIA GPU with at least 16 GB of VRAM and RTX 5070 Ti performance or better** and matching Habitat-Sim and Habitat-Lab versions (0.3.3 or later). We tested 0.3.3. For newer releases, run the installation check below.

For the tested Ubuntu 24.04 setup, use a Python 3.9 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) environment and follow the official guides for [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280) (CUDA 12.8), [Habitat-Sim 0.3.3](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) and [Habitat-Lab 0.3.3](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation). Select `withbullet` for Habitat-Sim and add `headless` on servers without a display. Only the core Habitat-Lab package is needed.

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
conda install -y -c conda-forge scikit-fmm=2025.1.29
python -m pip install -r requirements.txt
printf '\n/config.yaml\n/models\n/data\n/output/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

### Datasets

We evaluated ACRE on the **HM3Dv1 and HM3Dv2** validation splits. Each split pairs 3D scenes with ObjectNav episodes.

- **3D scenes** provide indoor environments, navigation meshes and semantic annotations. Request [Matterport access](https://matterport.com/habitat-matterport-3d-research-dataset) and follow the [Habitat-Sim guide](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility). From the repository root, use the scene UID below with `--data-path "$PWD/data"`.
- **ObjectNav episodes** specify the start pose and target category for each run. In the [Habitat-Lab guide](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md#task-datasets), find *Object goal navigation* and choose HM3DSem-v0.1 (v1) or HM3DSem-v0.2 (v2). Keep the entire `val/` directory, including `content/`.

| Validation split | Scenes | Episodes | Scene UID | `task.dataset_path` |
| --- | ---: | ---: | --- | --- |
| HM3Dv1 | 20 | 2,000 | `hm3d_val_v0.1` | `data/datasets/objectnav/hm3d/v1/val/val.json.gz` |
| HM3Dv2 (default) | 36 | 1,000 | `hm3d_val_v0.2` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |

Set `task.dataset_path` in `config.yaml` to select a split (see the [example](config.example.yaml)). If installing both versions, download v2 scenes before v1 so that `hm3d` points to v1. For v2, create a separate link to its scenes.

```bash
ln -sfnT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

### Pretrained models

On both splits, ACRE uses **YOLO11x** by default to detect objects. **FastSAM-x** uses the detection boxes to generate object masks for semantic mapping. Follow the Ultralytics guides to obtain the weights.

| Official guide | Task | Local checkpoint |
| --- | --- | --- |
| [YOLO11](https://docs.ultralytics.com/models/yolo11/) | Object detection | `models/yolo11x.pt` |
| [FastSAM](https://docs.ultralytics.com/models/fast-sam/#available-models-supported-tasks-and-operating-modes) | Instance segmentation | `models/FastSAM-x.pt` |

### Running ACRE

Run this check for each selected dataset. It loads the episodes, renders one frame and runs both models without API keys.

```bash
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

Set `llm.api_key` in `config.yaml` with a [DeepSeek key](https://platform.deepseek.com/api_keys). To enable visual verification, also set `vlm.api_key` with a [DashScope key](https://bailian.console.aliyun.com/). Keep keys private. API requests may incur charges.

```bash
python main.py
```

- **Single episode** · Set `task.episode_index` to select an episode. The video and final map are saved in `output/`. On a server without a display, run `ACRE_DISABLE_VISUALIZATION=1 python main.py` to skip visualization and recording.
- **Batch evaluation** · Set `task.evaluation_mode: true` and run the same command. `task.evaluation_episodes` defaults to 10. Set it to `0` for the full split. Metrics appear in `[RESULT_JSON]` and logs in `output/batch_logs/`.

### Citation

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

## 简体中文

**ACRE** 结合 RGB-D 观测、语义建图和视觉语言模型复核，在陌生室内环境中寻找指定物体。演示视频和实验结果见[项目主页](https://waink12138.github.io/ACRE/zh.html)。

### 安装

**论文实验环境**　我们在 Habitat 中评测 ACRE，硬件为 Intel Core Ultra 7 265K 处理器和 NVIDIA GeForce RTX 5070 Ti 显卡。

**部署建议**　推荐使用显存至少 16 GB 的 NVIDIA 显卡，性能达到 RTX 5070 Ti 或以上。Habitat-Sim 和 Habitat-Lab 建议使用相同版本（0.3.3 或更高）。本仓库已验证 0.3.3，使用新版时请先运行下方自检。

如需沿用实测环境，请在 Ubuntu 24.04 上使用 Python 3.9 的 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) 环境，按官方指南安装 [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280)（CUDA 12.8）、[Habitat-Sim 0.3.3](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) 和 [Habitat-Lab 0.3.3](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation)。Habitat-Sim 选择 `withbullet`，无显示器的服务器加上 `headless`。Habitat-Lab 只需安装核心包。

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
conda install -y -c conda-forge scikit-fmm=2025.1.29
python -m pip install -r requirements.txt
printf '\n/config.yaml\n/models\n/data\n/output/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

### 数据集

论文在 **HM3Dv1 和 HM3Dv2** 验证集上评测了 ACRE。每个版本都需要配套的三维场景和 ObjectNav 导航任务。

- **三维场景**提供室内环境、导航网格和语义标注。先向 [Matterport 申请访问权限](https://matterport.com/habitat-matterport-3d-research-dataset)，再按 [Habitat-Sim 官方指南](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility)下载。在仓库根目录使用下表中的场景 UID 和 `--data-path "$PWD/data"`。
- **导航任务**指定每个回合的起点和目标类别。按 [Habitat-Lab 官方指南](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md#task-datasets)选择 *Object goal navigation* 下的 HM3DSem-v0.1（v1）或 HM3DSem-v0.2（v2）。保留完整的 `val/` 目录及其 `content/` 子目录。

| 验证集 | 场景数 | 回合数 | 场景 UID | `task.dataset_path` |
| --- | ---: | ---: | --- | --- |
| HM3Dv1 | 20 | 2,000 | `hm3d_val_v0.1` | `data/datasets/objectnav/hm3d/v1/val/val.json.gz` |
| HM3Dv2（默认） | 36 | 1,000 | `hm3d_val_v0.2` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |

在 `config.yaml` 中用 `task.dataset_path` 切换验证集，参见[示例配置](config.example.yaml)。若两版都安装，先下载 v2 场景，再下载 v1 场景，让 `hm3d` 指向 v1。使用 v2 时，为其场景目录建立独立链接。

```bash
ln -sfnT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

### 预训练模型

在两个验证集上，ACRE 默认使用 **YOLO11x** 检测目标，再用 **FastSAM-x** 根据检测框生成物体掩码，用于语义建图。请按 Ultralytics 官方指南获取以下权重。

| 官方指南 | 模型用途 | 本地权重路径 |
| --- | --- | --- |
| [YOLO11](https://docs.ultralytics.com/zh/models/yolo11/) | 目标检测 | `models/yolo11x.pt` |
| [FastSAM](https://docs.ultralytics.com/zh/models/fast-sam/#available-models-supported-tasks-and-operating-modes) | 实例分割 | `models/FastSAM-x.pt` |

### 运行指南

切换数据集后，运行以下命令检查任务文件、渲染一帧图像并测试两个模型，无需 API 密钥。

```bash
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

在 `config.yaml` 的 `llm.api_key` 中填入 [DeepSeek 密钥](https://platform.deepseek.com/api_keys)。如需视觉复核，再将[阿里云百炼密钥](https://bailian.console.aliyun.com/)填入 `vlm.api_key`。请勿公开密钥，调用 API 可能产生费用。

```bash
python main.py
```

- **单回合** · 用 `task.episode_index` 选择回合。视频和最终语义地图保存在 `output/`。无显示器的服务器可运行 `ACRE_DISABLE_VISUALIZATION=1 python main.py` 关闭可视化和录制。
- **批量评测** · 设置 `task.evaluation_mode: true` 后执行相同的启动命令。`task.evaluation_episodes` 默认为 10，设为 `0` 可评测整个验证集。汇总指标见终端的 `[RESULT_JSON]`，日志保存在 `output/batch_logs/`。

### 引用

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
