<p align="center">
  <a href="./README.md"><strong>English</strong></a> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<h1 align="center">ACRE</h1>

<p align="center">
  <strong>Adaptive Contextual Reasoning for Exploration in<br>VLM-Assisted Zero-Shot Object Navigation</strong>
</p>

<p align="center">
  Guangyu Chen<sup>1</sup> · Yuanzhi Ni<sup>1,*</sup> · Ruizhe Ye<sup>2</sup> · Zhenshu Zhu<sup>3</sup><br>
  <sup>1</sup> Jiangnan University · <sup>2</sup> Wenzhou Vocational College of Science and Technology<br>
  <sup>3</sup> Jiangsu Jinling Institute of Intelligent Manufacturing<br>
  <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="#method">Method</a> · <a href="#main-results">Results</a> · <a href="#ablation-studies">Ablations</a> · <a href="#running-acre">Run ACRE</a> · <a href="#citation">Citation</a>
</p>

**ACRE** tackles zero-shot object navigation. Given an object category, the agent searches an unfamiliar environment without training for that scene or category. It builds a map from RGB-D observations and its pose, uses a vision-language model (VLM) to check detections, and draws on a large language model (LLM) to guide exploration.

ACRE achieves a success rate of **58.6% on HM3Dv1** and **70.0% on HM3Dv2**.

![An agent searches for a toilet. First-person views on the left correspond to decisions along the blue path, with the reasoning for each decision on the right.](docs/assets/exploration.jpg)

*Figure 1 · Finding a toilet.* A bare hallway offers few clues, so the agent explores nearby space. Kitchen appliances suggest looking elsewhere. When a toilet comes into view, the VLM checks the detection before the agent approaches.

## Method

![ACRE uses RGB-D input and pose to build a semantic map, chooses between a target and an exploration frontier, then plans the next action.](docs/assets/framework.png)

*Figure 2 · The ACRE navigation loop.* Each action gives the agent a new view, which can reinforce or overturn an earlier detection.

1. **Verify detections and update the map.** The LLM lists objects that make the target more or less likely nearby. YOLO11 handles known categories, YOLO-World handles open vocabulary, and FastSAM segments the detections. ACRE combines the VLM's assessment of a candidate target with the detector's confidence. Bayesian log-odds updates then accumulate evidence across views in a 2D semantic map. [Perception](core/perception.py) · [Mapping](core/mapping.py) · [Temporal fusion](utils/l3mvn_mapping.py)
2. **Choose where to explore.** A frontier is a traversable boundary between explored and unknown space. When clues are weak, ACRE favors frontiers that reveal more of the map. As positive evidence grows, the policy gives more weight to nearby objects associated with the target. Negative cues and travel cost lower a frontier's score. [Exploration policy](core/policy.py)
3. **Approach a reachable goal.** Once a target region meets the confidence and area thresholds, the agent switches from exploring to approaching it. Breadth-first search finds a reachable point near the target, and the Fast Marching Method (FMM) plans the path. If later observations weaken the evidence below threshold, exploration resumes. [Local navigation](core/navigation.py) · [FMM planner](utils/fmm_planner.py)

## Main results

The paper evaluates six categories in Habitat across **2,000 validation episodes in 20 HM3Dv1 scenes** and **1,000 in 36 HM3Dv2 scenes**. The targets are chair, sofa, bed, toilet, TV monitor and plant.

**SR** measures the percentage of successful episodes. **SPL** weights each success by path efficiency relative to the shortest route. Higher percentages are better. A dash indicates an unreported result.

| Method | HM3Dv1 SR ↑ | HM3Dv1 SPL ↑ | HM3Dv2 SR ↑ | HM3Dv2 SPL ↑ |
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

*Table II · Navigation performance.* On HM3Dv2, ACRE improves SR by **12.0 percentage points** over InstructNav and SPL by **1.3 points** over VLFM, the strongest baselines for the respective metrics in this comparison.

## Ablation studies

**How much do multiple views help?** On HM3Dv2, removing temporal fusion lowers SR from 70.0% to 58.2%. Keeping only the highest confidence seen so far recovers some of that loss, but a single confident mistake can persist on the map.

<details>
<summary>Table III · Detection and mapping on HM3Dv1 and HM3Dv2</summary>

| Variant | HM3Dv1 SR ↑ | HM3Dv1 SPL ↑ | HM3Dv2 SR ↑ | HM3Dv2 SPL ↑ |
|:---|---:|---:|---:|---:|
| No VLM verification | 50.8 | 20.9 | 65.6 | 26.1 |
| No VLM, higher detection threshold | 53.7 | 21.6 | 66.6 | 26.4 |
| Maximum probability across views | 55.1 | 22.3 | 68.1 | 26.2 |
| No temporal fusion | 41.9 | 18.5 | 58.2 | 20.6 |
| **ACRE** | **58.6** | **25.5** | **70.0** | **28.8** |

</details>

**When should the agent rely on context?** On HM3Dv2, giving semantics and geometry equal weight yields 68.1% SR. Adapting their weights to the available clues raises SR to 70.0%. Removing the penalty for negative context reduces SR to 69.3%.

<details>
<summary>Table IV · Exploration on HM3Dv2</summary>

| Variant | SR ↑ | SPL ↑ | Soft SPL ↑ |
|:---|---:|---:|---:|
| Geometry only | 66.8 | 27.4 | 31.3 |
| Semantics only | 65.9 | 27.3 | 30.7 |
| Fixed weighting (λ = 0.5) | 68.1 | 27.9 | 31.4 |
| No negative context penalty | 69.3 | 28.2 | 31.6 |
| **ACRE** | **70.0** | **28.8** | **32.1** |

Soft SPL also credits partial progress toward the target.

</details>

## Running ACRE

The commands below assume Python 3.9, [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) and [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3, and CUDA-enabled PyTorch. Prepare matching HM3D scenes and ObjectNav validation episodes, then run these commands from the repository root.

```bash
python -m pip install "numpy<2" "opencv-python<4.12" ultralytics openai \
  numpy-quaternion scikit-fmm scikit-image pyyaml "imageio[ffmpeg]"
mkdir -p models
cp -n config.example.yaml config.yaml
```

1. Set `simulator.scene_dataset_root` to your Habitat-Lab root or scene datasets directory. Point `task.dataset_path` to the corresponding `val.json.gz`.
2. Place `yolo11x.pt` and `FastSAM-x.pt` in `models/`. For open-vocabulary detection, also provide `yolov8x-worldv2.pt`. You can change these paths under `mapping`.
3. Set `llm.api_key` and `vlm.api_key` in your local `config.yaml`. An empty VLM key skips verification. Keep keys out of version control.

Run `python main.py` after choosing a mode in `config.yaml`.

- **Single episode** · Keep `task.evaluation_mode` set to `false` and choose `task.episode_index`. The video and final semantic map are saved to `output/`.
- **Batch evaluation** · Set `task.evaluation_mode` to `true` and choose `task.evaluation_episodes` (`0` runs the entire split). Batch mode skips rendering and prints aggregate metrics as `[RESULT_JSON]`.

<details>
<summary>Paper settings and differences from the example configuration</summary>

The paper uses DeepSeek-R1 and Qwen3-VL-Flash. The [example configuration](config.example.yaml) specifies `deepseek-v4-flash` as the LLM. The following settings also differ from Table I.

| Configuration key | Paper | Example |
|:---|---:|---:|
| `mapping.detection_conf_threshold` | 0.2 | 0.1 |
| `policy.frontier_context_radius_m` | 1.0 | 3.0 |
| `policy.semantic_context_confidence_threshold` | 0.5 | 0 |
| `policy.lambda_min` | 0.2 | 0 |
| `policy.lambda_max` | 0.8 | 1 |
| `policy.lambda_threshold` | 0.5 | 0.8 |
| `policy.delta_cost_weight` | 0.1 | 0.05 |

</details>

## Citation

```bibtex
@misc{chen_acre,
  title  = {{ACRE}: Adaptive Contextual Reasoning for Exploration in {VLM}-Assisted Zero-Shot Object Navigation},
  author = {Chen, Guangyu and Ni, Yuanzhi and Ye, Ruizhe and Zhu, Zhenshu},
  url    = {https://github.com/WAINK12138/ACRE}
}
```
