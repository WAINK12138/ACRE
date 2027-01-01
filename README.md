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

[Installation](#installation) · [Datasets](#datasets) · [Models](#pretrained-models) · [Configuration](#configuration) · [Run](#running-acre) · [Citation](#citation)

**ACRE** uses RGB-D observations, semantic mapping and vision-language verification to find objects in unfamiliar indoor environments. See the [project page](https://waink12138.github.io/ACRE/) for videos and results.

**First run** · Start with one HM3Dv2 episode. You only need v2 for this walkthrough. Apply for [HM3D access](https://matterport.com/habitat-matterport-3d-research-dataset) early. You can verify the installation before entering any model API keys.

### Installation

The paper used Habitat, an Intel Core Ultra 7 265K and an NVIDIA GeForce RTX 5070 Ti. For similar performance, we recommend an RTX 5070 Ti or better with at least 16 GB of VRAM. The minimum has not been measured.

#### 1. Clone ACRE

The commands below use Bash on Ubuntu 24.04 with Git, [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) and a CUDA 12.8 compatible NVIDIA driver. Run them in order from the same terminal.

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
```

Run all remaining commands from the `ACRE/` repository root.

#### 2. Create the environment and install Habitat-Sim

Use the tested [Habitat-Sim](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) 0.3.3 build. On a server without a display, add `headless` after `withbullet` before running this command.

```bash
conda create -y -n acre --override-channels -c conda-forge -c aihabitat \
  python=3.9 pip numpy=1.26.4 pillow=10.4.0 scipy=1.13.1 numba=0.60.0 \
  quaternion=2023.0.4 scikit-fmm=2025.1.29 habitat-sim=0.3.3 withbullet
conda activate acre
```

#### 3. Install PyTorch, Habitat-Lab and ACRE dependencies

This example pairs [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280) (CUDA 12.8) with [Habitat-Lab](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation) 0.3.3. The editable install uses the inner `habitat-lab/` directory. Keep the checkout next to ACRE. For newer Habitat releases, match the Sim and Lab versions and rerun the check in step 7.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 --branch v0.3.3 \
  https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
python -m pip install -e ../habitat-lab/habitat-lab -r requirements.txt
python -m pip check
```

Check that `pip check` reports `No broken requirements found.`.

### Datasets

The paper evaluates both validation splits. Each needs matching 3D scenes and ObjectNav episodes.

| Validation split | Scenes | Episodes | Scene UID | ObjectNav task |
| --- | ---: | ---: | --- | --- |
| HM3Dv2 (default) | 36 | 1,000 | `hm3d_val_v0.2` | HM3DSem-v0.2 |
| HM3Dv1 | 20 | 2,000 | `hm3d_val_v0.1` | HM3DSem-v0.1 |

#### 4. Prepare HM3Dv2

1. **Scenes** · Follow the [Habitat-Sim download guide](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility) with your Matterport token. Use `--uids hm3d_val_v0.2 --data-path "$PWD/data"` for the full validation scenes, including navigation meshes and semantic annotations.
2. **Episodes** · In the [Habitat-Lab task list](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md#task-datasets), select *Object goal navigation* for **HM3DSem-v0.2**. Extract the entire `val/` folder to `data/datasets/objectnav/hm3d/v2/val/`. The files specify each episode’s start pose and target category.

The v2 episodes look for `hm3d_v0.2`. If the Habitat downloader only created `hm3d`, create the following link once. Skip this command if the v2 directory already exists.

```bash
ln -sT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

<details>
<summary>Optional · Use HM3Dv1 or keep both versions</summary>

Use the same guides with `hm3d_val_v0.1` and HM3DSem-v0.1. The v1 scenes belong under `data/scene_datasets/hm3d/`. To keep both versions, fetch v2 first, create the direct link above, then fetch v1. Habitat updates `hm3d` to the most recent download.

After creating `config.yaml` in step 6, set `task.dataset_path` to the corresponding file and repeat the check in step 7.

- HM3Dv1 · `data/datasets/objectnav/hm3d/v1/val/val.json.gz`
- HM3Dv2 · `data/datasets/objectnav/hm3d/v2/val/val.json.gz`

</details>

### Pretrained models

#### 5. Prepare the weights

Both splits use the same two models. Follow the Ultralytics guides and save the weights in `models/` (create it if needed).

| Official guide | Use in ACRE | Local path |
| --- | --- | --- |
| [YOLO11x](https://docs.ultralytics.com/models/yolo11/) | Detect objects in RGB frames | `models/yolo11x.pt` |
| [FastSAM-x](https://docs.ultralytics.com/models/fast-sam/#available-models-supported-tasks-and-operating-modes) | Generate object masks for semantic mapping | `models/FastSAM-x.pt` |

### Configuration

#### 6. Create the local configuration

Copy the [template](config.example.yaml) without overwriting an existing file. Keep keys in `config.yaml`, which Git ignores. Leave both keys blank for the local check.

```bash
cp -n config.example.yaml config.yaml
chmod 600 config.yaml
```

Keep `simulator.scene_dataset_root` set to `.` for the default HM3Dv2 setup.

<details>
<summary>Check the expected directory layout</summary>

```text
ACRE/
├── config.yaml
├── models/
│   ├── yolo11x.pt
│   └── FastSAM-x.pt
└── data/
    ├── datasets/objectnav/hm3d/v2/val/
    │   ├── val.json.gz
    │   └── content/
    └── scene_datasets/hm3d_v0.2/
        ├── hm3d_annotated_basis.scene_dataset_config.json
        └── val/
```

</details>

### Running ACRE

#### 7. Verify the installation without API keys

This checks the dataset, renders one RGB-D frame and runs both local models. In a new terminal, return to `ACRE/` and run `conda activate acre` first.

```bash
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

Look for these lines on HM3Dv2. For HM3Dv1 the first line should report 2,000 episodes in 20 scenes.

```text
Found 1000 episodes in 36 scenes.
Inference OK: models/yolo11x.pt
Inference OK: models/FastSAM-x.pt
ACRE installation check passed.
```

#### 8. Configure the APIs and run one episode

Enter the keys in `config.yaml` before starting navigation. API calls may incur charges.

| Key | Default model | Purpose |
| --- | --- | --- |
| [`llm.api_key`](https://platform.deepseek.com/api_keys) | `deepseek-v4-flash` | Required for prompt generation and semantic scoring |
| [`vlm.api_key`](https://bailian.console.aliyun.com/) | `qwen3-vl-flash` | Enables visual verification. Leave blank to skip it. |

The paper used DeepSeek-R1 and Qwen3-VL-Flash. For benchmark comparisons, also check the parameters in Table I of the [paper](https://ieeexplore.ieee.org/abstract/document/11801302).

Keep `task.evaluation_mode: false` and `task.episode_index: 0` for your first run. Choose **one** command.

**Desktop** · The monitor opens and the program saves the video and final map in `output/`.

```bash
python main.py
```

**Headless server** · Disable the window and recording. Habitat still renders sensor inputs.

```bash
ACRE_DISABLE_VISUALIZATION=1 python main.py
```

A completed episode prints `[RESULT_JSON]` with success, SPL and soft SPL. A success value of zero means the agent missed the goal.

#### 9. Batch evaluation (optional)

Set `task.evaluation_mode: true` in `config.yaml` and run `python main.py` again. The default is 10 episodes with one worker. Set `task.evaluation_episodes` to `0` for the entire split. Batch runs skip recording. Check the completed count in `[RESULT_JSON]` and the logs in `output/batch_logs/`. Set `evaluation_mode` back to `false` for single episodes.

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

[安装](#安装) · [数据集](#数据集) · [模型](#预训练模型) · [配置](#配置) · [运行](#运行指南) · [引用](#引用)

**ACRE** 结合 RGB-D 观测、语义建图和视觉语言模型复核，在陌生室内环境中寻找指定物体。演示视频和实验结果见[项目主页](https://waink12138.github.io/ACRE/zh.html)。

**首次运行**　建议先用 HM3Dv2 跑一个回合，只需准备 v2 数据。请提前向 [Matterport 申请场景访问权限](https://matterport.com/habitat-matterport-3d-research-dataset)。完成本地自检后再填写模型 API 密钥。

### 安装

论文实验使用 Habitat、Intel Core Ultra 7 265K 和 NVIDIA GeForce RTX 5070 Ti。建议使用性能与 RTX 5070 Ti 相当或更高、显存至少 16 GB 的 NVIDIA 显卡。最低显存需求尚未测试。

#### 1. 克隆 ACRE

以下命令基于 Ubuntu 24.04 和 Bash，需要 Git、[Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) 及支持 CUDA 12.8 的 NVIDIA 驱动。请在同一终端依次执行。

```bash
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
```

后续命令均在 `ACRE/` 仓库根目录执行。

#### 2. 创建环境并安装 Habitat-Sim

使用已验证的 [Habitat-Sim](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3#installation) 0.3.3。无显示器的服务器请先在下方命令的 `withbullet` 后加上 `headless`。

```bash
conda create -y -n acre --override-channels -c conda-forge -c aihabitat \
  python=3.9 pip numpy=1.26.4 pillow=10.4.0 scipy=1.13.1 numba=0.60.0 \
  quaternion=2023.0.4 scikit-fmm=2025.1.29 habitat-sim=0.3.3 withbullet
conda activate acre
```

#### 3. 安装 PyTorch、Habitat-Lab 和项目依赖

以下命令安装 [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280)（CUDA 12.8）和 [Habitat-Lab](https://github.com/facebookresearch/habitat-lab/tree/v0.3.3#installation) 0.3.3。可编辑安装指向第二层 `habitat-lab/` 目录，请保留与 ACRE 同级的源码目录。如使用新版 Habitat，建议 Sim 和 Lab 版本一致，并重新自检。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 --branch v0.3.3 \
  https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
python -m pip install -e ../habitat-lab/habitat-lab -r requirements.txt
python -m pip check
```

确认 `pip check` 输出 `No broken requirements found.`。

### 数据集

论文在两个验证集上评测了 ACRE。每个版本都需要配套的三维场景和 ObjectNav 导航任务。

| 验证集 | 场景数 | 回合数 | 场景 UID | ObjectNav 任务 |
| --- | ---: | ---: | --- | --- |
| HM3Dv2（默认） | 36 | 1,000 | `hm3d_val_v0.2` | HM3DSem-v0.2 |
| HM3Dv1 | 20 | 2,000 | `hm3d_val_v0.1` | HM3DSem-v0.1 |

#### 4. 准备 HM3Dv2

1. **三维场景**　取得 Matterport 令牌后，按 [Habitat-Sim 下载指南](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#downloading-hm3d-with-the-download-utility)操作。使用参数 `--uids hm3d_val_v0.2 --data-path "$PWD/data"` 获取完整验证场景、导航网格和语义标注。
2. **导航任务**　在 [Habitat-Lab 任务列表](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md#task-datasets)中找到 *Object goal navigation*，选择 **HM3DSem-v0.2**。将完整的 `val/` 目录解压到 `data/datasets/objectnav/hm3d/v2/val/`。这些文件指定每个回合的起点、朝向和目标类别。

v2 任务会读取 `hm3d_v0.2`。如果 Habitat 下载器只创建了 `hm3d`，执行一次以下命令。已有正确的 `hm3d_v0.2` 目录时可跳过。

```bash
ln -sT ../versioned_data/hm3d-0.2/hm3d data/scene_datasets/hm3d_v0.2
```

<details>
<summary>可选 · 使用 HM3Dv1 或同时保留两个版本</summary>

按相同的官方指南选择 `hm3d_val_v0.1` 和 HM3DSem-v0.1。v1 场景目录为 `data/scene_datasets/hm3d/`。若两版共存，请先下载 v2，按上方命令建立直达 v2 的链接，再下载 v1。Habitat 会让 `hm3d` 指向最后下载的版本。

完成第 6 步后，在 `config.yaml` 中把 `task.dataset_path` 设为对应文件路径，再执行第 7 步自检。

- HM3Dv1 · `data/datasets/objectnav/hm3d/v1/val/val.json.gz`
- HM3Dv2 · `data/datasets/objectnav/hm3d/v2/val/val.json.gz`

</details>

### 预训练模型

#### 5. 准备模型权重

两个验证集共用以下模型。按 Ultralytics 官方指南获取权重，放入仓库的 `models/` 目录。若目录不存在，请先创建。

| 官方指南 | 在 ACRE 中的用途 | 本地路径 |
| --- | --- | --- |
| [YOLO11x](https://docs.ultralytics.com/zh/models/yolo11/) | 在 RGB 图像中检测物体 | `models/yolo11x.pt` |
| [FastSAM-x](https://docs.ultralytics.com/zh/models/fast-sam/#available-models-supported-tasks-and-operating-modes) | 根据检测框生成物体掩码，用于语义建图 | `models/FastSAM-x.pt` |

### 配置

#### 6. 创建本地配置

从[示例配置](config.example.yaml)创建本地文件，已有配置会保留。密钥只填入 Git 已忽略的 `config.yaml`。自检阶段可以先留空。

```bash
cp -n config.example.yaml config.yaml
chmod 600 config.yaml
```

默认使用 HM3Dv2，保留 `simulator.scene_dataset_root: .`。

<details>
<summary>查看默认目录结构</summary>

```text
ACRE/
├── config.yaml
├── models/
│   ├── yolo11x.pt
│   └── FastSAM-x.pt
└── data/
    ├── datasets/objectnav/hm3d/v2/val/
    │   ├── val.json.gz
    │   └── content/
    └── scene_datasets/hm3d_v0.2/
        ├── hm3d_annotated_basis.scene_dataset_config.json
        └── val/
```

</details>

### 运行指南

#### 7. 无需密钥的安装自检

自检会读取验证集、渲染一帧 RGB-D 图像并运行两个本地模型。如果重新打开了终端，请先回到 `ACRE/` 并执行 `conda activate acre`。

```bash
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

使用 HM3Dv2 时，检查输出中是否包含以下几行。使用 HM3Dv1 时，首行应显示 2,000 个回合、20 个场景。

```text
Found 1000 episodes in 36 scenes.
Inference OK: models/yolo11x.pt
Inference OK: models/FastSAM-x.pt
ACRE installation check passed.
```

#### 8. 配置 API 并运行一个回合

开始导航前，在 `config.yaml` 中填写密钥。调用 API 可能产生费用。

| 密钥字段 | 默认模型 | 用途 |
| --- | --- | --- |
| [`llm.api_key`](https://platform.deepseek.com/api_keys) | `deepseek-v4-flash` | 必填，用于提示词生成和语义评分 |
| [`vlm.api_key`](https://bailian.console.aliyun.com/) | `qwen3-vl-flash` | 用于视觉复核，留空则跳过此步骤。 |

论文实验使用 DeepSeek-R1 和 Qwen3-VL-Flash。如需复现实验，还请对照[论文](https://ieeexplore.ieee.org/abstract/document/11801302)表 I 核对参数。

首次运行保留 `task.evaluation_mode: false` 和 `task.episode_index: 0`。根据环境**任选一条**启动命令。

**桌面环境**　打开实时窗口，视频和最终语义地图保存在 `output/`。

```bash
python main.py
```

**无显示器的服务器**　关闭窗口和录制，Habitat 仍会渲染传感器图像。

```bash
ACRE_DISABLE_VISUALIZATION=1 python main.py
```

回合结束时，终端会以 `[RESULT_JSON]` 输出成功标记、SPL 和 Soft SPL。`success` 为 0 表示该回合未完成导航目标。

#### 9. 批量评测（可选）

将 `config.yaml` 中的 `task.evaluation_mode` 设为 `true`，再运行 `python main.py`。默认用一个进程评测前 10 个回合。将 `task.evaluation_episodes` 设为 `0` 可评测整个验证集。批量模式关闭录制，请核对 `[RESULT_JSON]` 中实际完成的回合数和 `output/batch_logs/` 中的日志。恢复单回合时将 `evaluation_mode` 改回 `false`。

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
