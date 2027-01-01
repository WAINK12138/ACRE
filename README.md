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

> Tested on Ubuntu 24.04 with Python 3.9, an NVIDIA GPU and PyTorch 2.8.0 (CUDA 12.8).

In a Python 3.9 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) environment, install [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280), [Habitat-Sim 0.3.3](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) and [Habitat-Lab 0.3.3](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation) using the official guides. Choose `withbullet` for Habitat-Sim and add `headless` on servers without a display. For Habitat-Lab, check out the `v0.3.3` tag and install only the core package.

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
conda install -y -c conda-forge scikit-fmm=2025.1.29
python -m pip install -r requirements.txt
printf '\n/config.yaml\n/models\n/data\n/output/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

### Datasets

Run all commands from the repository root. The default paths in [config.example.yaml](config.example.yaml) expect these files.

| Resource | Where to put it |
| --- | --- |
| [yolo11x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt) and [FastSAM-x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt) | Save both checkpoints in `models/`. |
| [ObjectNav HM3Dv2 episodes](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip) | Extract the archive’s `val/` folder, including `val.json.gz` and `content/`, to `data/datasets/objectnav/hm3d/v2/val/`. |
| [HM3D v0.2 scenes](https://matterport.com/habitat-matterport-3d-research-dataset) | Request Matterport access, then follow the [Habitat download guide](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility) with `--uids hm3d_val_v0.2 --data-path "$PWD/data"`. |

If `data/scene_datasets/` contains `hm3d` but lacks `hm3d_v0.2`, create a link for the episodes.

```bash
ln -sT hm3d data/scene_datasets/hm3d_v0.2
```

### Running ACRE

Check the data, render one frame and run both models without API keys. The full validation split contains 1,000 episodes across 36 scenes.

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

> 测试环境为 Ubuntu 24.04、Python 3.9、NVIDIA 显卡和 PyTorch 2.8.0（CUDA 12.8）。

在 Python 3.9 的 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) 环境中，按官方指南安装 [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280)、[Habitat-Sim 0.3.3](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) 和 [Habitat-Lab 0.3.3](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation)。Habitat-Sim 选择 `withbullet`，无显示器的服务器再加上 `headless`。Habitat-Lab 请切换到 `v0.3.3` 标签，只安装核心包。

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
conda install -y -c conda-forge scikit-fmm=2025.1.29
python -m pip install -r requirements.txt
printf '\n/config.yaml\n/models\n/data\n/output/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

### 数据集

以下命令均在仓库根目录执行。按[示例配置](config.example.yaml)的默认路径准备文件。

| 资源 | 存放位置 |
| --- | --- |
| [yolo11x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt) 和 [FastSAM-x.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt) | 两个权重文件都放到 `models/`。 |
| [ObjectNav HM3Dv2 导航任务](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip) | 将压缩包中 `val/` 下的 `val.json.gz` 和 `content/` 解压到 `data/datasets/objectnav/hm3d/v2/val/`。 |
| [HM3D v0.2 场景](https://matterport.com/habitat-matterport-3d-research-dataset) | 申请 Matterport 访问权限后，按 [Habitat 官方下载指南](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility)操作，参数使用 `--uids hm3d_val_v0.2 --data-path "$PWD/data"`。 |

若 `data/scene_datasets/` 下只有 `hm3d`，请创建任务文件引用的 `hm3d_v0.2` 软链接。

```bash
ln -sT hm3d data/scene_datasets/hm3d_v0.2
```

### 运行指南

先检查数据、渲染一帧图像并运行两个模型。自检无需 API 密钥。完整验证集包含 36 个场景、1,000 个回合。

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
