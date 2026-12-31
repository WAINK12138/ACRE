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

**ACRE** finds objects in unseen indoor scenes using RGB-D observations, a semantic map and vision-language verification. See the [project page](https://waink12138.github.io/ACRE/) for the system diagram, videos and benchmark results.

[Installation](#installation) · [Datasets](#datasets) · [Running ACRE](#running-acre) · [Citation](#citation)

## Installation

> The local checks below were run on Ubuntu 24.04 x86-64 with an RTX 5070 Ti, NVIDIA driver 580.126.09, Python 3.9, PyTorch 2.8.0 (CUDA 12.8) and Habitat 0.3.3.

Use **Bash** and an NVIDIA GPU. Apply for [HM3D access](https://matterport.com/habitat-matterport-3d-research-dataset) early. The simulator needs licensed scenes, and navigation uses a [DeepSeek API key](https://platform.deepseek.com/api_keys). You can test rendering and local inference before setting up any model API.

### 1. System dependencies

#### 1.1 Ubuntu and NVIDIA driver

```bash
sudo apt update
sudo apt install -y git curl wget unzip tar bzip2 build-essential nano \
  libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxkbcommon-x11-0
nvidia-smi
```

Check that `nvidia-smi` lists the GPU and supports CUDA 12.8 or later for the wheel below. If the driver is missing, install it on the host, reboot, then run `nvidia-smi` again.

```bash
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers install
```

#### 1.2 Conda

This initializes Conda in the current shell and installs [Miniforge](https://github.com/conda-forge/miniforge) if the `conda` command is unavailable. If you already have a local Conda installation, initialize it first.

```bash
if command -v conda >/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  if [ ! -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    installer=$(mktemp)
    wget -O "$installer" \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$installer" -b -p "$HOME/miniforge3"
  fi
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
conda --version
```

### 2. Repository and Python environment

#### 2.1 Clone ACRE

The following commands create a private local configuration file and exclude it, the data, weights and outputs from Git in this clone. Run the rest of the guide from `$HOME/ACRE`.

```bash
cd "$HOME"
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
printf '\n/config.yaml\n/models\n/data\n/output/\n__pycache__/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

#### 2.2 Habitat-Sim and numerical libraries

Use the prebuilt Conda package for `scikit-fmm`. On a server without a display, add `headless` after `withbullet` in the same command before creating the environment.

```bash
conda create -y -n acre --override-channels -c conda-forge -c aihabitat \
  python=3.9 pip pillow=10.4.0 numpy=1.26.4 scipy=1.13.1 numba=0.60.0 \
  quaternion=2023.0.4 scikit-fmm=2025.1.29 habitat-sim=0.3.3 withbullet
conda activate acre
```

#### 2.3 CUDA-enabled PyTorch

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

This wheel includes the CUDA runtime. If your driver requires a different build, keep the matching Torch and TorchVision versions from the [official PyTorch matrix](https://pytorch.org/get-started/previous-versions/#v280).

#### 2.4 Habitat-Lab and ACRE dependencies

Clone the matching Habitat-Lab tag next to ACRE. Keep the checkout in place after the editable install. The package directory is the **inner** `habitat-lab/` folder.

```bash
git clone --branch v0.3.3 --depth 1 \
  https://github.com/facebookresearch/habitat-lab.git "$HOME/habitat-lab"
python -m pip install -r requirements.txt -e "$HOME/habitat-lab/habitat-lab"
python -m pip check
python - <<'PY'
import habitat, habitat_sim, skfmm, torch
from main import create_habitat_config

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check nvidia-smi and the PyTorch wheel.")
print("GPU", torch.cuda.get_device_name(0))
PY
```

Continue when `pip check` reports `No broken requirements found` and the import test prints your GPU name. In a new terminal, run `source "$HOME/miniforge3/etc/profile.d/conda.sh"` if using Miniforge, then run `conda activate acre` and `cd "$HOME/ACRE"`.

### 3. Model weights

With `mapping.model_selection: auto`, the six HM3D targets use YOLO11 for detection and FastSAM for segmentation. Download both checkpoints (about 260 MB total).

```bash
mkdir -p models
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt
```

<details>
<summary>Optional models for open-vocabulary targets</summary>

For categories outside COCO and the six HM3D targets, or when using `mapping.model_selection: yoloworld`, install CLIP and download YOLO-World. Allow network access on first use for the CLIP weights. Keep `mapping.use_mask2former: false` for the setup in this guide.

```bash
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-worldv2.pt
python -m pip install git+https://github.com/ultralytics/CLIP.git
```

</details>

## Datasets

The [Habitat dataset guide](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md) lists tasks and scenes separately. This setup pairs **ObjectNav HM3Dv2 validation** with **HM3D v0.2 scenes**. Both are required.

### 4. ObjectNav validation episodes

The public archive is about 260 MB. Extract the validation split, including its per-scene files, and create the `v2` link used by [config.example.yaml](config.example.yaml).

```bash
task_dir=data/datasets/objectnav/hm3d
mkdir -p "$task_dir"
wget -c -P "$task_dir" \
  https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip
unzip -nq "$task_dir/objectnav_hm3d_v2.zip" 'objectnav_hm3d_v2/val/*' -d "$task_dir"
[ -e "$task_dir/v2" ] || ln -s objectnav_hm3d_v2 "$task_dir/v2"
test -s "$task_dir/v2/val/val.json.gz" && ls "$task_dir/v2/val"
```

### 5. HM3D validation scenes

After [Matterport approval](https://matterport.com/habitat-matterport-3d-research-dataset), generate an API token in [Developer Tools](https://my.matterport.com/settings/account/devtools). Enter the **token ID and secret** when prompted. Use a trusted machine since the Habitat downloader receives these values as command arguments.

Let Habitat create the `hm3d` link. The download group includes scene geometry, navigation meshes, semantic annotations and configuration files. Episodes refer to `hm3d_v0.2`, so the last command adds that name as a second link.

```bash
(
  set -e
  read -rp "Matterport token ID: " token_id
  read -rsp "Matterport token secret: " token_secret
  echo
  python -m habitat_sim.utils.datasets_download \
    --uids hm3d_val_v0.2 --data-path "$PWD/data" --no-replace \
    --username "$token_id" --password "$token_secret"
  cd data/scene_datasets
  test -s hm3d/hm3d_annotated_basis.scene_dataset_config.json
  [ -e hm3d_v0.2 ] || ln -s hm3d hm3d_v0.2
)
```

Check the layout from the repository root. If you already have the data, you can link an existing compatible data directory at `ACRE/data` instead of downloading it again.

```text
ACRE/
├── config.yaml
├── models/
│   ├── yolo11x.pt
│   └── FastSAM-x.pt
└── data/
    ├── datasets/objectnav/hm3d/v2/val/
    │   ├── val.json.gz
    │   └── content/*.json.gz
    └── scene_datasets/
        ├── hm3d/
        │   ├── hm3d_annotated_basis.scene_dataset_config.json
        │   └── val/<scene>/
        │       ├── *.basis.glb
        │       ├── *.basis.navmesh
        │       ├── *.semantic.glb
        │       └── *.semantic.txt
        └── hm3d_v0.2 -> hm3d
```

### 6. Verify the installation

The first check loads the task list and verifies the local files. The second renders one RGB-D frame and runs both models on the GPU. Neither calls the LLM or VLM.

```bash
python -m tool.check_install
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

For the complete validation split, expect `Found 1000 episodes in 36 scenes.`, an `Inference OK` line for each model, and `ACRE installation check passed.`.

## Running ACRE

### 7. Configure the model APIs

Open the local file, set the keys in the existing sections, then save with **Ctrl+O**, **Enter**, **Ctrl+X**. Keep this file private. Requests may incur charges.

```bash
nano config.yaml
```

| Setting | Purpose |
| --- | --- |
| `llm.api_key` | **Required** for prompt generation and semantic scoring. Use a [DeepSeek key](https://platform.deepseek.com/api_keys) with `deepseek-v4-flash` at `https://api.deepseek.com`. |
| `vlm.api_key` | Use a [DashScope key](https://bailian.console.aliyun.com/) for `qwen3-vl-flash` at `https://dashscope.aliyuncs.com/compatible-mode/v1`. Leaving it empty skips visual verification. |
| `simulator.scene_dataset_root` | Keep `.` when `data/scene_datasets/` is under ACRE. |
| `task.dataset_path` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |
| `simulator.gpu_device_id` | `0` selects the first visible NVIDIA GPU. |

If using a different provider or region, update the corresponding `base_url`, `model` and `api_key` together. The endpoint must support OpenAI-compatible chat completions.

> For comparisons with the [published results](https://ieeexplore.ieee.org/abstract/document/11801302), check Table I. The paper used DeepSeek-R1 and different detection and exploration parameters.

### 8. Run one episode

The example starts with `task.evaluation_mode: false` and `task.episode_index: 0`. Run **one** of the following commands. With a desktop display, use the live monitor and record a video.

```bash
python main.py
```

On a headless server, disable the monitor and recording. Habitat still renders the sensor input on the GPU.

```bash
ACRE_DISABLE_VISUALIZATION=1 python main.py
```

Both modes print a `[RESULT_JSON]` line with success, SPL and soft SPL. With visualization enabled, look for `output/output_demo_ep_*.mp4` and `output/semantic_map_final_ep_*.png`. Filenames use the Habitat episode ID, which can differ from the list index.

The raw recording shows detections above depth on the left and the online semantic map at top right. The black lower-right panel is intentionally empty. The project videos crop the recording to show the camera view and map.

### 9. Run a batch evaluation

The example uses one worker and ten episodes. The first command switches the local configuration to evaluation mode. Check the number of episodes before launching a longer run.

```bash
sed -i -E 's/^(  evaluation_mode: *)false/\1true/' config.yaml
python main.py
```

| `task` setting | Default | Meaning |
| --- | --- | --- |
| `evaluation_episodes` | `10` | Evaluate the first ten episodes. Set to `0` for the entire split. |
| `evaluation_parallel_batches` | `1` | Increase only if GPU memory and API rate limits allow. |
| `evaluation_batch_size` | `0` | Split work evenly. A positive value sets the episodes per batch. |

The terminal prints aggregate metrics in `[RESULT_JSON]`. Check the completed episode count and `output/batch_logs/batch_*.log` for errors. Batch runs skip visualization. Restore single-episode mode afterwards.

```bash
sed -i -E 's/^(  evaluation_mode: *)true/\1false/' config.yaml
```

### Troubleshooting

- **Import or dependency errors** · Activate `acre`, check `which python` and repeat step 2.4. Keep NumPy at 1.26.4 and Pillow at 10.4.0.
- **Missing scenes or NavMesh** · From `$HOME/ACRE`, run `readlink -f data/scene_datasets/hm3d_v0.2` and repeat step 6. Warnings about missing train or test scenes are expected with a validation-only download.
- **EGL or display errors** · Check the NVIDIA driver and GPU visibility. For a server, use the `headless` build in step 2.2 and the command in step 8.
- **API errors or skipped verification** · Check that the key, region and model match the endpoint. An empty VLM key disables verification. An empty LLM key prevents prompt generation.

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

## 简体中文

**ACRE** 结合 RGB-D 观测、语义地图和视觉语言模型复核，在陌生室内环境中寻找指定物体。[项目主页](https://waink12138.github.io/ACRE/zh.html)提供系统图、导航演示和实验结果。

[安装](#安装) · [数据集](#数据集) · [运行指南](#运行指南) · [引用](#引用)

## 安装

> 本地验证环境为 Ubuntu 24.04 x86-64、RTX 5070 Ti、NVIDIA 驱动 580.126.09、Python 3.9、PyTorch 2.8.0（CUDA 12.8）和 Habitat 0.3.3。

请在配有 NVIDIA 显卡的电脑上使用 **Bash** 执行以下命令。建议先向 [Matterport 申请 HM3D 场景访问权限](https://matterport.com/habitat-matterport-3d-research-dataset)。运行导航还需要 [DeepSeek API 密钥](https://platform.deepseek.com/api_keys)。在填写模型密钥之前，就可以检查仿真渲染和本地推理。

### 1. 系统依赖

#### 1.1 Ubuntu 和 NVIDIA 驱动

```bash
sudo apt update
sudo apt install -y git curl wget unzip tar bzip2 build-essential nano \
  libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxkbcommon-x11-0
nvidia-smi
```

确认 `nvidia-smi` 能识别显卡，且显示的最高 CUDA 版本为 12.8 或以上，以便使用下文的 PyTorch 安装包。如果没有安装驱动，请在宿主机执行以下命令，重启电脑后再次运行 `nvidia-smi`。

```bash
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers install
```

#### 1.2 Conda

以下命令会在当前终端初始化 Conda。如果找不到 `conda` 命令，就会安装 [Miniforge](https://github.com/conda-forge/miniforge)。如果电脑已有 Conda，请先加载已有的安装环境。

```bash
if command -v conda >/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  if [ ! -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    installer=$(mktemp)
    wget -O "$installer" \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$installer" -b -p "$HOME/miniforge3"
  fi
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
conda --version
```

### 2. 克隆项目并配置 Python 环境

#### 2.1 克隆 ACRE

以下命令创建仅当前用户可读写的本地配置文件，并让本次克隆的 Git 仓库忽略配置、数据、模型权重和运行结果。之后的命令都在 `$HOME/ACRE` 下执行。

```bash
cd "$HOME"
git clone https://github.com/WAINK12138/ACRE.git
cd ACRE
printf '\n/config.yaml\n/models\n/data\n/output/\n__pycache__/\n' >> .git/info/exclude
[ -e config.yaml ] || install -m 600 config.example.yaml config.yaml
```

#### 2.2 安装 Habitat-Sim 和数值计算依赖

通过 Conda 安装预编译的 `scikit-fmm`。如果使用无显示器的服务器，请在以下命令的 `withbullet` 后面加上 `headless`。

```bash
conda create -y -n acre --override-channels -c conda-forge -c aihabitat \
  python=3.9 pip pillow=10.4.0 numpy=1.26.4 scipy=1.13.1 numba=0.60.0 \
  quaternion=2023.0.4 scikit-fmm=2025.1.29 habitat-sim=0.3.3 withbullet
conda activate acre
```

#### 2.3 安装支持 CUDA 的 PyTorch

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

该安装包自带 CUDA 运行库。如需适配其他驱动版本，请在 [PyTorch 官方版本对照表](https://pytorch.org/get-started/previous-versions/#v280)中选择配套的 Torch 和 TorchVision。

#### 2.4 安装 Habitat-Lab 和 ACRE 依赖

将对应版本的 Habitat-Lab 克隆到 ACRE 的同级目录。安装时指向**第二层** `habitat-lab/` 目录。这里使用可编辑安装，安装完成后请保留源码目录。

```bash
git clone --branch v0.3.3 --depth 1 \
  https://github.com/facebookresearch/habitat-lab.git "$HOME/habitat-lab"
python -m pip install -r requirements.txt -e "$HOME/habitat-lab/habitat-lab"
python -m pip check
python - <<'PY'
import habitat, habitat_sim, skfmm, torch
from main import create_habitat_config

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check nvidia-smi and the PyTorch wheel.")
print("GPU", torch.cuda.get_device_name(0))
PY
```

看到 `No broken requirements found` 和显卡型号后再继续。重新打开终端时，若使用上述 Miniforge，请先执行 `source "$HOME/miniforge3/etc/profile.d/conda.sh"`，再执行 `conda activate acre` 和 `cd "$HOME/ACRE"`。

### 3. 下载模型权重

默认设置 `mapping.model_selection: auto` 会为 HM3D 的六类目标选择 YOLO11 做检测、FastSAM 做分割。两个权重合计约 260 MB。

```bash
mkdir -p models
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt
```

<details>
<summary>可选的开放词汇检测模型</summary>

如需搜索 COCO 和 HM3D 六类目标以外的物体，或手动设置 `mapping.model_selection: yoloworld`，请安装 CLIP 并下载 YOLO-World。首次使用时需联网下载 CLIP 权重。本指南保留 `mapping.use_mask2former: false`。

```bash
wget -c -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-worldv2.pt
python -m pip install git+https://github.com/ultralytics/CLIP.git
```

</details>

## 数据集

[Habitat 官方数据集指南](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md)将导航任务和三维场景分开提供。以下步骤配套使用 **ObjectNav HM3Dv2 验证任务**和 **HM3D v0.2 场景**，两者都需要准备。

### 4. 下载 ObjectNav 验证任务

公开压缩包约 260 MB。以下命令只解压验证集及各场景的任务文件，并创建 [config.example.yaml](config.example.yaml) 使用的 `v2` 软链接。

```bash
task_dir=data/datasets/objectnav/hm3d
mkdir -p "$task_dir"
wget -c -P "$task_dir" \
  https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip
unzip -nq "$task_dir/objectnav_hm3d_v2.zip" 'objectnav_hm3d_v2/val/*' -d "$task_dir"
[ -e "$task_dir/v2" ] || ln -s objectnav_hm3d_v2 "$task_dir/v2"
test -s "$task_dir/v2/val/val.json.gz" && ls "$task_dir/v2/val"
```

### 5. 下载 HM3D 验证场景

通过 [Matterport 审核](https://matterport.com/habitat-matterport-3d-research-dataset)后，在[开发者工具](https://my.matterport.com/settings/account/devtools)中生成 API 令牌。根据终端提示输入 **Token ID 和 Token Secret**。Habitat 下载器会通过命令参数接收令牌，请在可信电脑上操作。

请让 Habitat 自动创建 `hm3d` 链接。下载内容包括场景模型、导航网格、语义标注和配置文件。任务文件引用的目录名是 `hm3d_v0.2`，所以最后一条命令会为它建立软链接。

```bash
(
  set -e
  read -rp "Matterport token ID: " token_id
  read -rsp "Matterport token secret: " token_secret
  echo
  python -m habitat_sim.utils.datasets_download \
    --uids hm3d_val_v0.2 --data-path "$PWD/data" --no-replace \
    --username "$token_id" --password "$token_secret"
  cd data/scene_datasets
  test -s hm3d/hm3d_annotated_basis.scene_dataset_config.json
  [ -e hm3d_v0.2 ] || ln -s hm3d hm3d_v0.2
)
```

请在仓库根目录核对以下结构。如果已有完整且版本匹配的数据，也可以直接把已有数据目录软链接为 `ACRE/data`，跳过下载。

```text
ACRE/
├── config.yaml
├── models/
│   ├── yolo11x.pt
│   └── FastSAM-x.pt
└── data/
    ├── datasets/objectnav/hm3d/v2/val/
    │   ├── val.json.gz
    │   └── content/*.json.gz
    └── scene_datasets/
        ├── hm3d/
        │   ├── hm3d_annotated_basis.scene_dataset_config.json
        │   └── val/<scene>/
        │       ├── *.basis.glb
        │       ├── *.basis.navmesh
        │       ├── *.semantic.glb
        │       └── *.semantic.txt
        └── hm3d_v0.2 -> hm3d
```

### 6. 验证安装

第一条命令读取任务列表并检查本地文件。第二条命令渲染一帧 RGB-D 图像，在 GPU 上运行两个模型。两项检查都不会调用 LLM 或 VLM。

```bash
python -m tool.check_install
HABITAT_SIM_LOG=error python -m tool.check_install --render
```

完整验证集应显示 `Found 1000 episodes in 36 scenes.`，两个模型各输出一行 `Inference OK`，最后显示 `ACRE installation check passed.`。

## 运行指南

### 7. 配置模型 API

打开本地配置文件，在已有字段中填入密钥。按 **Ctrl+O**、**回车** 保存，按 **Ctrl+X** 退出。请妥善保管该文件，运行导航可能产生 API 费用。

```bash
nano config.yaml
```

| 配置项 | 作用 |
| --- | --- |
| `llm.api_key` | **必填**，用于生成提示词和语义评分。填写 [DeepSeek 密钥](https://platform.deepseek.com/api_keys)，默认模型为 `deepseek-v4-flash`，接口为 `https://api.deepseek.com`。 |
| `vlm.api_key` | 如需视觉复核，填写[阿里云百炼密钥](https://bailian.console.aliyun.com/)。默认模型为 `qwen3-vl-flash`，接口为 `https://dashscope.aliyuncs.com/compatible-mode/v1`。留空会跳过视觉复核。 |
| `simulator.scene_dataset_root` | 如果场景位于 ACRE 下的 `data/scene_datasets/`，保留 `.`。 |
| `task.dataset_path` | `data/datasets/objectnav/hm3d/v2/val/val.json.gz` |
| `simulator.gpu_device_id` | `0` 表示第一张可见的 NVIDIA 显卡。 |

如需更换服务商或区域，请同时调整对应的 `base_url`、`model` 和 `api_key`。接口需要兼容 OpenAI Chat Completions。

> 若要对照[论文结果](https://ieeexplore.ieee.org/abstract/document/11801302)，请核对论文表 I。论文使用 DeepSeek-R1，部分检测和探索参数也与示例配置不同。

### 8. 运行单个回合

示例配置使用 `task.evaluation_mode: false` 和 `task.episode_index: 0`。根据运行环境，**任选一条**命令。有桌面显示时，用以下命令打开实时窗口并录制视频。

```bash
python main.py
```

无显示器的服务器请用以下命令关闭窗口和录制。Habitat 仍会使用 GPU 渲染传感器图像。

```bash
ACRE_DISABLE_VISUALIZATION=1 python main.py
```

两种模式都会以 `[RESULT_JSON]` 输出成功标记、SPL 和 Soft SPL。开启可视化时，视频保存到 `output/output_demo_ep_*.mp4`，最终语义地图保存到 `output/semantic_map_final_ep_*.png`。文件名中的数字是 Habitat 回合 ID，可能与列表索引不同。

原始视频左上角是目标检测画面，左下角是深度图，右上角是实时构建的语义地图。右下角是预留的黑色空白区域，当前没有显示真值地图。项目页的演示视频裁取了相机画面和语义地图。

### 9. 批量评测

示例配置默认使用一个进程评测前十个回合。第一条命令会将本地配置切换到评测模式。大规模运行前，请先确认评测数量。

```bash
sed -i -E 's/^(  evaluation_mode: *)false/\1true/' config.yaml
python main.py
```

| `task` 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `evaluation_episodes` | `10` | 评测前十个回合。设为 `0` 时运行整个数据集划分。 |
| `evaluation_parallel_batches` | `1` | 并行进程数。增加前请确认显存和 API 速率限制。 |
| `evaluation_batch_size` | `0` | 均分回合。设为正数可指定每批的回合数。 |

终端会以 `[RESULT_JSON]` 输出汇总指标。请核对实际完成的回合数，异常可查阅 `output/batch_logs/batch_*.log`。批量评测关闭可视化。完成后执行以下命令恢复单回合模式。

```bash
sed -i -E 's/^(  evaluation_mode: *)true/\1false/' config.yaml
```

### 常见问题

- **导入失败或依赖冲突** · 激活 `acre`，用 `which python` 核对解释器，再执行第 2.4 步。保持 NumPy 1.26.4 和 Pillow 10.4.0。
- **缺少场景或 NavMesh** · 在 `$HOME/ACRE` 下执行 `readlink -f data/scene_datasets/hm3d_v0.2`，再执行第 6 步。只下载验证集时，可能会看到缺少训练集或测试集场景的警告。
- **EGL 或显示窗口报错** · 检查 NVIDIA 驱动和 GPU 可见性。无显示器的服务器请按第 2.2 步安装 `headless` 版本，并使用第 8 步的无窗口命令。
- **API 报错或跳过复核** · 核对密钥、区域、模型名称和接口地址。VLM 密钥留空会跳过视觉复核，LLM 密钥留空会导致提示词生成失败。

## 引用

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
