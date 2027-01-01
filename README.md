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

The paper evaluates **both HM3Dv1 and HM3Dv2**. Download the ObjectNav validation episodes below and extract each `val/` folder, including `content/`, so that `val.json.gz` matches the path in the table. To switch datasets, set `task.dataset_path` in `config.yaml` to the corresponding path (see the [example](config.example.yaml)).

| ObjectNav download | Scenes | Episodes | Habitat scene UID | `task.dataset_path` |
| --- | ---: | ---: | --- | --- |
| [HM3Dv1](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v1/objectnav_hm3d_v1.zip) | 20 | 2,000 | `hm3d_val_v0.1` | `data/datasets/objectnav/hm3d/v1/val/val.json.gz` |
| [HM3Dv2](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip) (default) | 36 | 1,000 | `hm3d_val_v0.2` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |

Request [Matterport access](https://matterport.com/habitat-matterport-3d-research-dataset) and follow the [Habitat download guide](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility) using the UID above and `--data-path "$PWD/data"` from the repository root. If installing both versions, download **v2 first, then v1**. Habitat points `hm3d` at the last download. For v2, create or update the `hm3d_v0.2` link to point directly to the v2 scenes.

```bash
ln -sfnT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

Save [yolo11x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt) and [FastSAM-x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt) in `models/` for both datasets.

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

论文在 **HM3Dv1 和 HM3Dv2** 两个验证集上进行了评测。点击表中数据集名称下载 ObjectNav 任务包，解压完整的 `val/` 目录（含 `content/`），使 `val.json.gz` 的位置与表中路径一致。切换数据集时，将 `config.yaml` 中的 `task.dataset_path` 改为对应路径，参见[示例配置](config.example.yaml)。

| ObjectNav 任务下载 | 场景数 | 回合数 | Habitat 场景 UID | `task.dataset_path` |
| --- | ---: | ---: | --- | --- |
| [HM3Dv1](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v1/objectnav_hm3d_v1.zip) | 20 | 2,000 | `hm3d_val_v0.1` | `data/datasets/objectnav/hm3d/v1/val/val.json.gz` |
| [HM3Dv2](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip)（默认） | 36 | 1,000 | `hm3d_val_v0.2` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |

申请 [Matterport 访问权限](https://matterport.com/habitat-matterport-3d-research-dataset)后，按 [Habitat 下载指南](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility)在仓库根目录使用表中的 UID 和 `--data-path "$PWD/data"` 下载场景。若两版都安装，请**先下载 v2，再下载 v1**，让 `hm3d` 指向最后下载的 v1。使用 v2 时，执行以下命令将 `hm3d_v0.2` 链接到独立的 v2 场景目录。

```bash
ln -sfnT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

两套数据集共用 [yolo11x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt) 和 [FastSAM-x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt)，请将两个权重文件放入 `models/`。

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
