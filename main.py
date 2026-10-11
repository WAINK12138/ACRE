"""主程序入口：加载任务 episode、初始化模拟器、运行感知-建图-策略-导航闭环。"""

import os
import json
import multiprocessing as mp
from contextlib import redirect_stderr, redirect_stdout

import cv2
import habitat
from habitat.config import get_config
import habitat_sim
import numpy as np
import torch
import yaml

from core.perception import PerceptionModule
from core.mapping import SemanticMappingModule
from core.policy import SemanticPolicyModule
from core.navigation import NavigationModule
from utils.pose import get_sim_location
from utils.visualization import (
    draw_detections,
    visualize_map,
)


def _run_episode_batch_worker(batch_id: int, episode_indices, cfg, output_dir):
    """
    功能：批次 worker：顺序执行该 batch 内的 episode，并返回逐回合指标  
    输入：batch_id（批次编号），episode_indices（该批次包含的 episode 索引列表）    
    输出：包含 batch_id 和该批次 episode 结果的字典列表，每个结果包含 success、spl、soft_spl 等指标
    """
    results = []
    errors = []
    batch_log_dir = os.path.join(output_dir, "batch_logs") # 每个 batch 的日志目录，存放该 batch 内所有 episode 的执行日志
    os.makedirs(batch_log_dir, exist_ok=True) # 确保日志目录存在
    batch_log_path = os.path.join(batch_log_dir, f"batch_{batch_id:03d}.log") # 每个 batch 的日志文件路径，命名为 batch_000.log、batch_001.log 等，方便区分和查看

    # 重定向 stdout 和 stderr 到 batch 日志文件，确保该 batch 内所有 episode 的执行日志都被记录下来，方便后续查看和调试
    with open(batch_log_path, "a", encoding="utf-8", buffering=1) as log_fp:
        with redirect_stdout(log_fp), redirect_stderr(log_fp):
            print(f"[Eval-Batch] batch={batch_id} 开始，episodes={list(map(int, episode_indices))}")

            # 限制本进程 CUDA 缓存池上限，防止随回合数膨胀 OOM
            # 0.30 × 15470 ≈ 4.64 GiB/worker (PyTorch pool)
            # + habitat native ~0.7 GiB = ~5.3 GiB/worker → 3 workers ≈ 16 GiB
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            torch.cuda.set_per_process_memory_fraction(0.30)

            hab_config = create_habitat_config(cfg) # 根据用户配置创建 Habitat-Lab 配置对象

            # ── 方案2：在 worker 级别创建重量级模型实例，跨 episode 复用 ──
            # YOLO (~200MB) 和 FastSAM (~1.5GB) 只需初始化一次
            llm_config = cfg.get('llm', {})
            llm_model = llm_config.get('model', 'deepseek-reasoner')
            llm_api_key = llm_config.get('api_key', '')
            llm_base_url = llm_config.get('base_url', 'https://api.deepseek.com')
            vlm_config = cfg.get('vlm', {})
            vlm_model = vlm_config.get('model', 'qwen3.7-plus')
            vlm_api_key = vlm_config.get('api_key', None)
            vlm_base_url = vlm_config.get('base_url', 'https://dashscope.aliyuncs.com/compatible-mode/v1')

            shared_perception = PerceptionModule(
                cfg,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                vlm_api_key=vlm_api_key,
                vlm_base_url=vlm_base_url,
                vlm_model=vlm_model
            )
            shared_mapper = SemanticMappingModule(cfg)
            print(f"[Eval-Batch] 重量级模型已加载 (YOLO + FastSAM)，总计 ~2GB")

            env = None
            try:
                env = habitat.Env(config=hab_config)
                all_episodes = list(env.episodes)

                # 顺序执行该 batch 内的 episode，单个 batch 只初始化一次 Env，后续通过 env.reset 复用
                # 重量级模型（perception / mapper）也跨 episode 复用，仅调用 reset() 重置地图状态
                for episode_index in episode_indices:
                    try:
                        selected_episode = all_episodes[int(episode_index) % len(all_episodes)]
                        result = _run_single_episode_on_env(
                            env,
                            cfg,
                            selected_episode,
                            output_dir,
                            force_disable_visualization=True,
                            perception=shared_perception,
                            mapper=shared_mapper,
                        )
                        result["episode_index"] = int(episode_index)
                        results.append(result)
                    except Exception as e:
                        error_text = f"batch={batch_id}, episode={episode_index} 失败：{e}"
                        errors.append(error_text)
                        print(f"[Eval-Batch] {error_text}")
                    finally:
                        # 回合间清理 PyTorch CUDA 缓存池，避免长期运行产生显存碎片
                        torch.cuda.empty_cache()
            except Exception as e:
                error_text = f"batch={batch_id} 初始化或执行失败：{e}"
                errors.append(error_text)
                print(f"[Eval-Batch] {error_text}")
            finally:
                if env is not None:
                    env.close()
                cv2.destroyAllWindows()
            print(f"[Eval-Batch] batch={batch_id} 结束，日志写入 {batch_log_path}")

    # 收集 VLM 统计信息（直接从 batch 日志解析，比对象属性更可靠）
    vlm_total_time = 0.0
    vlm_call_count = 0
    try:
        import re as _re
        with open(batch_log_path, "r") as _lf:
            for _line in _lf:
                if "[VLM]" in _line:
                    vlm_call_count += 1
                    _m = _re.search(r'耗时[：:]\s*([\d.]+)s', _line)
                    if _m:
                        vlm_total_time += float(_m.group(1))
    except Exception:
        pass

    return {
        "batch_id": int(batch_id),
        "results": results,
        "errors": errors,
        "log_path": batch_log_path,
        "vlm_total_time": vlm_total_time,
        "vlm_call_count": vlm_call_count,
    }


def _split_episode_indices(episode_indices, batch_size: int, batch_count: int):
    """
    功能：根据 batch_size 或 batch_count 切分 episode 索引  
    输入：episode 索引列表、batch_size   
    输出：切分后的 episode 索引列表（列表的列表，每个子列表是一个 batch 的 episode 索引）   
    """
    if not episode_indices:
        return []

    if batch_size > 0:
        batch_size = max(1, int(batch_size))
        return [episode_indices[i:i + batch_size] for i in range(0, len(episode_indices), batch_size)]

    batch_count = max(1, int(batch_count))
    chunk_size = (len(episode_indices) + batch_count - 1) // batch_count
    chunk_size = max(1, chunk_size)
    return [episode_indices[i:i + chunk_size] for i in range(0, len(episode_indices), chunk_size)]


def _run_evaluation_batches(cfg, episode_indices, output_dir):
    """
    功能：按配置把 episode 切成多个 batch，并在多个 worker 中并行运行   
    输入：配置字典、episode 索引列表、输出目录  
    输出：评测结果汇总字典，包含每个 episode 的 success、spl、soft_spl 等指标列表
    """
    task_cfg = cfg.get('task', {}) # 从配置中获取 task 相关设置
    parallel_batches = int(task_cfg.get('evaluation_parallel_batches', 1)) # 并行 batch 数量
    batch_size = int(task_cfg.get('evaluation_batch_size', 0)) # 每个 batch 的 episode 数量，优先级高于 parallel_batches
    parallel_batches = max(1, parallel_batches) # 确保至少一个 worker

    batches = _split_episode_indices(episode_indices, batch_size, parallel_batches) # 切分 episode 索引成多个 batch
    batches = [batch for batch in batches if len(batch) > 0] # 过滤掉空 batch
    # 如果没有有效的 batch，直接返回空结果
    if len(batches) == 0:
        print("[Eval] 没有可运行的 episode。")
        return {
            'episodes': 0,
            'success': [],
            'spl': [],
            'soft_spl': []
        }

    worker_num = min(parallel_batches, len(batches)) # 实际 worker（进程） 数量不超过 batch 数量
    print(f"[Eval] 评测模式开启：episodes={len(episode_indices)}, batches={len(batches)}, workers={worker_num}")
    # 日志输出当前的切分策略，帮助用户理解 batch_size 和 parallel_batches 的实际效果
    if batch_size > 0:
        print(f"[Eval] 按固定 batch_size={batch_size} 切分")
    else:
        print(f"[Eval] 按 evaluation_parallel_batches={parallel_batches} 均分切分")

    # 使用 multiprocessing Pool 来并行执行 batch worker
    if worker_num > 1: # 只有在需要并行时才使用 multiprocessing，单 worker 时直接顺序执行，避免不必要的进程开销
        ctx = mp.get_context("spawn") # Windows 和某些环境下需要 "spawn" 启动方式，确保每个子进程环境干净
        # 功能：使用 Pool 的 starmap 方法并行执行 batch worker，每个 worker 处理一个 batch 的 episode
        with ctx.Pool(processes=worker_num) as pool:
            batch_outputs = pool.starmap(
                _run_episode_batch_worker,
                [(batch_id, batch, cfg, output_dir) for batch_id, batch in enumerate(batches)]
            )
    else:
        batch_outputs = [
            _run_episode_batch_worker(batch_id, batch, cfg, output_dir)
            for batch_id, batch in enumerate(batches)
        ]
    # 收集每个 batch 的日志路径，提示用户查看详细日志以了解每个 batch 内部的执行情况和可能的错误
    batch_log_paths = [batch_output.get('log_path') for batch_output in batch_outputs if batch_output.get('log_path')]
    if batch_log_paths:
        print(f"[Eval] 每个 batch 的详细日志已写入: {os.path.abspath(os.path.join(output_dir, 'batch_logs'))}")

    # 汇总所有 batch 的结果，提取每个 episode 的 success、spl、soft_spl 等指标，构建最终的评测结果字典
    success_list = []
    spl_list = []
    soft_spl_list = []

    # 遍历每个 batch 的输出，提取其中的 episode 结果，并将 success、spl、soft_spl 等指标添加到对应的列表中
    for batch_output in batch_outputs:
        for result in batch_output.get('results', []):
            success_list.append(float(result.get('success', 0.0) or 0.0))
            spl_list.append(float(result.get('spl', 0.0) or 0.0))
            soft_spl_list.append(float(result.get('soft_spl', 0.0) or 0.0))

    # 汇总 VLM 统计信息（跨 batch 加权平均响应时间）
    vlm_total_time_sum = 0.0
    vlm_call_count_sum = 0
    for batch_output in batch_outputs:
        vlm_total_time_sum += batch_output.get('vlm_total_time', 0.0)
        vlm_call_count_sum += batch_output.get('vlm_call_count', 0)

    summary = {
        'episodes': len(success_list),
        'success': success_list,
        'spl': spl_list,
        'soft_spl': soft_spl_list,
        'vlm_total_time': vlm_total_time_sum,
        'vlm_call_count': vlm_call_count_sum,
    }

    if len(success_list) > 0:
        print("\n" + "#" * 80)
        print("[汇总结果]")
        print(f"Episodes: {len(success_list)}")
        print(f"SR (平均): {np.mean(success_list):.4f}")
        print(f"SPL (平均): {np.mean(spl_list):.4f}")
        print(f"Soft SPL (平均): {np.mean(soft_spl_list):.4f}")
        print("#" * 80)
        if vlm_call_count_sum > 0:
            vlm_avg_time = vlm_total_time_sum / vlm_call_count_sum
            print(f"VLM 总调用: {vlm_call_count_sum} 次")
            print(f"VLM 总耗时: {vlm_total_time_sum:.1f}s")
            print(f"VLM 平均响应时间: {vlm_avg_time:.3f}s")
        print("#" * 80)
    else:
        print("[Eval] 未获得任何有效 episode 结果。")

    return summary


def create_habitat_config(user_cfg):
    """
    根据 config.yaml 构建 Habitat-Lab 配置 (OmegaConf adapter)  
    输入: 从 config.yaml 读取的配置字典  
    输出: hab_config (OmegaConf) - 可直接传递给 habitat.Env 的配置  
    """
    from omegaconf import OmegaConf, open_dict

    try:
        config = get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml")
    except Exception:
        config = get_config()

    OmegaConf.set_readonly(config, False)

    # Dataset，确保路径正确指向用户指定的数据集位置
    config.habitat.dataset.data_path = user_cfg['task']['dataset_path']
    scene_root = user_cfg['simulator']['scene_dataset_root']
    if os.path.exists(os.path.join(scene_root, "data", "scene_datasets")):
        config.habitat.dataset.scenes_dir = os.path.join(scene_root, "data", "scene_datasets")
    else:
        config.habitat.dataset.scenes_dir = scene_root

    # Simulator，根据用户配置调整分辨率、FOV、传感器设置等
    sim_cfg = config.habitat.simulator
    agent_cfg = sim_cfg.agents.main_agent

    # 修正 HM3D 场景数据集配置路径（默认 hm3d_v0.2 可能不存在）
    scene_cfg_candidates = [
        os.path.join(config.habitat.dataset.scenes_dir, "hm3d", "hm3d_annotated_basis.scene_dataset_config.json"),
        os.path.join(config.habitat.dataset.scenes_dir, "hm3d_annotated_basis.scene_dataset_config.json"),
        os.path.join(scene_root, "data", "scene_datasets", "hm3d", "hm3d_annotated_basis.scene_dataset_config.json"),
        os.path.join(scene_root, "hm3d_annotated_basis.scene_dataset_config.json"),
    ]
    scene_dataset_config = next((p for p in scene_cfg_candidates if os.path.exists(p)), None)
    if scene_dataset_config:
        with open_dict(sim_cfg):
            sim_cfg.scene_dataset = scene_dataset_config

    sim_cfg.habitat_sim_v0.gpu_device_id = user_cfg['simulator']['gpu_device_id']
    sim_cfg.habitat_sim_v0.allow_sliding = True

    res_h = user_cfg['simulator']['resolution'][0]
    res_w = user_cfg['simulator']['resolution'][1]
    fov = user_cfg['simulator'].get('fov', 90)

    if 'rgb_sensor' in agent_cfg.sim_sensors:
        agent_cfg.sim_sensors.rgb_sensor.height = res_h
        agent_cfg.sim_sensors.rgb_sensor.width = res_w
        agent_cfg.sim_sensors.rgb_sensor.hfov = fov

    if 'depth_sensor' in agent_cfg.sim_sensors:
        agent_cfg.sim_sensors.depth_sensor.height = res_h
        agent_cfg.sim_sensors.depth_sensor.width = res_w
        agent_cfg.sim_sensors.depth_sensor.hfov = fov

    if 'semantic_sensor' not in agent_cfg.sim_sensors:
        rgb_conf = agent_cfg.sim_sensors.rgb_sensor
        semantic_conf = OmegaConf.to_container(rgb_conf)
        semantic_conf['type'] = "HabitatSimSemanticSensor"
        with open_dict(agent_cfg.sim_sensors):
            agent_cfg.sim_sensors.semantic_sensor = semantic_conf

    agent_cfg.sim_sensors.semantic_sensor.height = res_h
    agent_cfg.sim_sensors.semantic_sensor.width = res_w
    agent_cfg.sim_sensors.semantic_sensor.hfov = fov

    if 'success' in config.habitat.task.measurements:
        config.habitat.task.measurements.success.success_distance = user_cfg['navigation']['success_distance']

    config.habitat.environment.max_episode_steps = user_cfg['navigation']['max_steps']

    return config


def _run_single_episode_on_env(env, cfg, selected_episode, output_dir,
                                force_disable_visualization=False,
                                perception=None, mapper=None):
    """
    功能：在已有 Habitat Env 上运行单个 episode（通过 env.reset 复用环境）
    输入：env、配置字典、episode 对象、输出目录
          perception/mapper - 可选的复用模块（方案2：weight级共享，只需调用 reset() 重置状态）
    输出：单回合结果字典，包含 success、spl、soft_spl
    """
    # 选择 episode
    print(f"[Habitat] 加载 Episode ID: {selected_episode.episode_id}")
    print(f"[Habitat] 场景 ID: {selected_episode.scene_id}")
    print(f"[Habitat] 目标类别: {selected_episode.object_category}")

    env.episodes = [selected_episode]
    obs = env.reset()
    sim = env.sim

    # 打印当前场景已加载的语义对象数量（地图真值语义）
    semantic_obj_count = 0
    if sim.semantic_scene is not None and getattr(sim.semantic_scene, "objects", None):
        semantic_obj_count = len(sim.semantic_scene.objects)
    print(f"[模拟器] 真值(GT)语义对象数量: {semantic_obj_count}")

    # 确保 NavMesh 已加载（评估指标计算依赖），如果未加载则尝试重新计算
    if not sim.pathfinder.is_loaded:
        print("[模拟器] 未找到 NavMesh，正在重新计算...")
        nav_settings = habitat_sim.NavMeshSettings()
        nav_settings.set_defaults()
        sim.recompute_navmesh(sim.pathfinder, nav_settings)

    # 打印智能体起始位置
    start_pos = env.sim.get_agent_state().position
    print(f"[模拟器] 智能体起始位置: {start_pos}")

    # --- Modules Init --- 初始化各模块
    llm_config = cfg.get('llm', {})
    llm_model = llm_config.get('model', 'deepseek-reasoner')
    llm_api_key = llm_config.get('api_key', '')
    llm_base_url = llm_config.get('base_url', 'https://api.deepseek.com')

    # VLM 配置（可选）
    vlm_config = cfg.get('vlm', {})
    vlm_model = vlm_config.get('model', 'qwen3.7-plus')
    vlm_api_key = vlm_config.get('api_key', None)
    vlm_base_url = vlm_config.get('base_url', 'https://dashscope.aliyuncs.com/compatible-mode/v1')

    perception = perception or PerceptionModule(
        cfg,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        vlm_api_key=vlm_api_key,
        vlm_base_url=vlm_base_url,
        vlm_model=vlm_model
    )
    mapper = mapper or SemanticMappingModule(cfg)
    policy = SemanticPolicyModule(cfg)
    navigator = NavigationModule(cfg)

    # 读取目标类别（从 episode 中读取）
    goal_category = selected_episode.object_category
    if not goal_category:
        raise RuntimeError("Episode 缺少目标类别 object_category。")
    print(f"=== 任务开始: 寻找 [{goal_category}] ===")
    # 设置策略模块的目标类别
    policy.set_goal_category(goal_category)

    # --- Video Init (使用 .mp4 + 动态尺寸) --- 初始化视频录制
    video_path = os.path.join(output_dir, f"output_demo_ep_{selected_episode.episode_id}.mp4")
    fps = 5.0
    video_writer = None
    video_backend = None
    preferred_fourcc = ["mp4v", "avc1", "H264", "X264"]
    enable_visualization = (not force_disable_visualization) and (os.environ.get("ACRE_DISABLE_VISUALIZATION", "0") != "1")
    if enable_visualization:
        print(f"=== 视频录制已配置: {video_path} ===")

    # 动作映射 (Habitat v0.3 小写 action keys)
    action_map = {
        "move_forward": "move_forward",
        "turn_left": "turn_left",
        "turn_right": "turn_right",
        "look_up": "look_up",
        "look_down": "look_down",
        "stop": "stop"
    }

    # =======================================
    #     可视化辅助函数（可在旋转时调用）
    # =======================================
    def _render_frame(*, step, cur_r, cur_c, grid_map, goal_grid, navigator,
                      rgb, depth_in, detections, agent_heading_deg=None):
        """渲染一帧可视化画面，并写入视频。
        可安全地在旋转 continue 前或主循环底部调用。
        返回 (video_writer, video_backend) 以便外部持有最新状态。
        """
        nonlocal video_writer, video_backend, preferred_fourcc, video_path, fps, sim, goal_category
        if not enable_visualization:
            return
        bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        vis_detections = []
        # 使用与建图一致的深度预处理与分位数裁剪逻辑，确保可视化掩码一致
        depth_vis = depth_in
        if depth_vis.ndim == 3 and depth_vis.shape[2] == 1:
            depth_vis = depth_vis.squeeze(2)
        depth_clean_vis = depth_vis.copy()
        min_d = mapper.args.depth_min
        max_d = mapper.args.depth_max
        for i in range(depth_clean_vis.shape[1]):
            col = depth_clean_vis[:, i]
            col[col == 0.] = col.max()
        depth_clean_vis[depth_clean_vis > 0.99] = 0.
        depth_clean_vis[depth_clean_vis == 0] = 100.0
        depth_clean_vis = min_d * 100.0 + depth_clean_vis * (max_d - min_d) * 100.0
        sem_seg = None
        if getattr(mapper, "use_mask2former", False):
            sem_seg = mapper._get_mask2former_sem_seg(rgb)
        for det in detections:
            det_vis = dict(det)
            x1, y1, x2, y2 = map(int, det_vis['box'])
            x1 = max(0, min(rgb.shape[1] - 1, x1))
            x2 = max(0, min(rgb.shape[1], x2))
            y1 = max(0, min(rgb.shape[0] - 1, y1))
            y2 = max(0, min(rgb.shape[0], y2))
            if x1 < x2 and y1 < y2:
                mask = None
                if sem_seg is not None:
                    mask = mapper._get_mask2former_mask(
                        sem_seg,
                        np.array([x1, y1, x2, y2], dtype=np.float32),
                        det_vis.get('label', ''),
                    )
                if mask is None:
                    mask = mapper._predict_fastsam_mask(
                        rgb,
                        np.array([x1, y1, x2, y2], dtype=np.float32),
                        det_vis.get('label', ''),
                    )
                if mask is not None:
                    # 分位数裁剪，剔除掩码内极端深度离群点
                    depth_mask = mask > 0.5
                    if np.any(depth_mask):
                        valid_depth = (depth_clean_vis >= min_d * 100.0) & (depth_clean_vis <= max_d * 100.0)
                        depth_samples = depth_clean_vis[depth_mask & valid_depth]
                        if depth_samples.size >= mapper.mask_depth_min_pixels:
                            q_low = np.quantile(depth_samples, mapper.mask_depth_quantile_low)
                            q_high = np.quantile(depth_samples, mapper.mask_depth_quantile_high)
                            depth_consistent = (depth_clean_vis >= q_low) & (depth_clean_vis <= q_high)
                            mask = mask * depth_consistent.astype(np.float32)
                    det_vis['mask'] = mask
            vis_detections.append(det_vis)

        vis_view = draw_detections(bgr_img, vis_detections)
        if vis_view.shape[0] != 480:
            vis_view = cv2.resize(vis_view, (640, 480))

        # ── 灰度深度图第一人称视角（近黑远白） ──
        depth_for_vis = depth_clean_vis.copy()
        depth_max_cm = max_d * 100.0
        if depth_max_cm > 0:
            depth_norm = np.clip(depth_for_vis / depth_max_cm, 0, 1)
        else:
            depth_norm = np.zeros_like(depth_for_vis, dtype=np.float32)
        depth_gray = (depth_norm * 255).astype(np.uint8)
        depth_gray[depth_for_vis <= 0.1] = 0  # 无效深度显示为黑色
        depth_firstperson = cv2.resize(depth_gray, (640, 480))
        depth_firstperson_bgr = cv2.cvtColor(depth_firstperson, cv2.COLOR_GRAY2BGR)

        # ── 俯视语义地图 ──
        vis_map_topdown = visualize_map(grid_map,
                                      agent_grid_pos=[cur_r, cur_c],
                                      goal_grid_pos=goal_grid,
                                      collision_map=navigator.collision_map,
                                      agent_heading_deg=agent_heading_deg)
        vis_map_topdown = cv2.resize(vis_map_topdown, (480, 480), interpolation=cv2.INTER_NEAREST)

        # ── 2×2 布局：左列=RGB+深度，右列=语义地图+空白 ──
        left_col = np.vstack((vis_view, depth_firstperson_bgr))        # 960×640
        right_blank = np.zeros((480, 480, 3), dtype=np.uint8)          # 黑色空白
        right_col = np.vstack((vis_map_topdown, right_blank))          # 960×480
        combined_frame = np.hstack((left_col, right_col))              # 960×1120
        # 在每一帧左上角标注对应步骤编号，便于日志与视频对齐
        step_watermark = f"step={step:03d}"
        cv2.putText(combined_frame, step_watermark, (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(combined_frame, step_watermark, (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # 自动检测尺寸并初始化 Writer
        if video_writer is None:
            h, w = combined_frame.shape[:2]
            # 优先尝试 imageio + ffmpeg 写 MP4（更稳定）
            try:
                import imageio
                video_writer = imageio.get_writer(
                    video_path,
                    fps=fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=None,
                )
                video_backend = "imageio"
                print(f"[视频] 写入器已初始化: imageio/libx264 {w}x{h}")
            except Exception:
                video_writer = None

            # 若 imageio 不可用，则退回 OpenCV 编码器
            if video_writer is None:
                for codec in preferred_fourcc:
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
                    if writer.isOpened():
                        video_writer = writer
                        video_backend = "opencv"
                        print(f"[视频] 写入器已初始化: {codec} {w}x{h}")
                        break

            if video_writer is None:
                print("[视频] 无法打开 MP4 编码器，请检查 OpenCV/FFmpeg 支持。")

        # 写入视频帧
        if video_writer is not None:
            if video_backend == "imageio":
                video_writer.append_data(cv2.cvtColor(combined_frame, cv2.COLOR_BGR2RGB))
            else:
                video_writer.write(combined_frame)
        try:
            cv2.imshow("ACRE-ObjNav Monitor", combined_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt("用户通过 'q' 键终止")
        except Exception:
            pass

    # =======================================
    #                主循环
    # =======================================

    max_steps = cfg['navigation']['max_steps']

    # 设置感知模块的提示词（基于目标类别）
    prompts = perception.set_prompts(goal_category)
    mapper.reset(len(prompts), prompt_list=prompts)
    
    # 设置策略模块的提示词列表（用于通道索引到类别名称的映射）
    policy.set_prompt_list(prompts)
    policy.set_positive_prompts(perception.positive_classes)
    policy.set_negative_prompts(perception.negative_classes)

    # 当前追踪的长期目标点 (持久化，不会每步重选)
    current_goal_grid = None
    # 当前步的目标点（由 need_reselect 块赋值，提前初始化为 None 供 _render_frame 安全调用）
    goal_grid = None
    # 上一步的目标点 (用于检测 new_goal)
    last_goal_grid = None
    # 从配置文件读取，默认 0.5 米
    goal_reached_radius = cfg['policy'].get('goal_reached_radius', 0.5)
    goal_reached_radius_grid = int(goal_reached_radius * 100.0 / mapper.map_resolution)
    fallback_reached_radius = cfg['policy'].get('fallback_reached_radius', goal_reached_radius)
    fallback_reached_radius_grid = int(fallback_reached_radius * 100.0 / mapper.map_resolution)
    # 前沿点重选间隔步数
    frontier_reselect_interval = cfg['policy'].get('frontier_reselect_interval', 25)
    # 距离上次重选前沿点的步数
    steps_since_last_reselect = 0
    # 卡住检测参数
    stuck_threshold_steps = cfg['policy'].get('stuck_threshold_steps', 10)  # 连续小位移步数阈值
    stuck_displacement_grid = max(1, int(cfg['policy'].get('stuck_displacement_m', 0.15) * 100.0 / mapper.map_resolution))
    stuck_steps = 0
    stuck_window_start_pos = None  # 卡住检测窗口起点（网格坐标），None=窗口未开始
    last_pos_grid = None
    # 俯仰角 (由 navigator 维护，传递给 mapper)
    eve_angle = 0.0
    # 保底点验证旋转计数器（到达保底点后原地旋转一圈确认目标是否存在）
    fallback_rotation_remaining = 0
    fallback_seen_during_rotation = False
    # 旋转步数计数器：回合开始无前沿点时，在主循环中依次执行原地旋转，
    # 每步都被主循环 step 编号，不再走独立旋转循环
    rotation_remaining = 0
    # 记录上一步执行的动作名（用于卡住检测排除抬头/低头）
    last_hab_action = None
    # 高置信度帧内检测持久化点：一旦检测到就锁定，目标上图或被黑名单清除后才更新
    high_conf_persistent_grid = None
    metrics = None

    # 复位 VLM 计时统计（perception 跨 episode 复用）
    if perception.vlm_client:
        perception.vlm_client.total_time = 0.0
        perception.vlm_client.call_count = 0

    # 主循环开始
    for step in range(max_steps):
        # 如果上一轮已发 stop（如保底旋转确认目标后 continue 至此），收集指标并退出
        if env.episode_over:
            metrics = env.get_metrics()
            print("\n=== Episode 结束 ===")
            print(f"Success: {metrics.get('success')}")
            print(f"SPL: {metrics.get('spl')}")
            print(f"Soft SPL: {metrics.get('soft_spl')}")
            print(f"Distance to Goal: {metrics.get('distance_to_goal')}")
            if perception.vlm_client:
                vlm = perception.vlm_client
                if vlm.call_count > 0:
                    print(f"[VLM] 本回合共 {vlm.call_count} 次调用，平均耗时 {vlm.total_time/vlm.call_count:.1f}s")
            break

        # A. Data: 读取传感器观测与当前位姿
        rgb = obs["rgb"][:, :, :3]
        semantic = obs.get("semantic")
        agent_state = env.sim.get_agent_state()

        # B. Perception & Mapping: 检测 -> 建图
        depth_in = obs["depth"]
        if depth_in.ndim == 3 and depth_in.shape[2] == 1:
            depth_in = depth_in.squeeze(2)
        _fov = cfg['simulator'].get('fov', 90)
        _res = cfg['simulator'].get('resolution', [960, 1280])
        detections = perception.detect(rgb, depth_img=depth_in, fov_deg=_fov, img_w=_res[1], img_h=_res[0])
        mapper_obs = {
            "depth_sensor": depth_in,
            "color_sensor": rgb,
            "semantic_sensor": semantic
        }
        # 每步都更新地图（转弯时朝向变化会投影新区域，必须融合进地图）
        mapper.update(mapper_obs, agent_state, detections, eve_angle=eve_angle)
        grid_map = mapper.grid_map

        # C. Policy: 选择全局目标（前沿点）
        # 从 L3MVN 内部 global_pose 获取 agent 在地图上的位置和朝向
        cp = mapper.global_pose[0].cpu().numpy()
        cur_c = int(np.clip(cp[0] * 100.0 / mapper.map_resolution, 0, mapper.map_dim - 1))
        cur_r = int(np.clip(cp[1] * 100.0 / mapper.map_resolution, 0, mapper.map_dim - 1))
        heading_deg = float(cp[2])  # 机器人朝向（度），用于可视化箭头
        # 卡住检测：以一步为起始步，后面连续 stuck_threshold_steps 步都没走出起始步的 stuck_displacement_m 范围则判定卡住（排除抬头/低头动作）
        if last_pos_grid is not None and last_hab_action not in ("look_up", "look_down"):
            if stuck_window_start_pos is None:
                # 以当前步为起始步，记录起点位置
                stuck_window_start_pos = np.array([cur_r, cur_c])
                stuck_steps = 1
            else:
                # 检查是否走出了起始步的 stuck_displacement_m 范围
                dist_from_start = np.linalg.norm(np.array([cur_r, cur_c]) - stuck_window_start_pos)
                if dist_from_start >= stuck_displacement_grid:
                    # 走出了范围 → 不卡住，复位
                    stuck_steps = 0
                    stuck_window_start_pos = None
                else:
                    if stuck_steps < stuck_threshold_steps:
                        stuck_steps += 1
                    # 达到阈值后 stuck_steps 保持，下游触发卡住处理
        else:
            stuck_steps = 0
            stuck_window_start_pos = None
        last_pos_grid = np.array([cur_r, cur_c])

        frontiers = mapper.get_frontiers()

        # 到达回合步数上限 → 直接 stop，让模拟器正确记录指标
        # 此检查必须放在旋转 / 保底旋转逻辑之前，确保任何状态下都能输出 stop
        if step == max_steps - 1:
            print(f"[Main] 达到最大步数上限 ({max_steps})，主动停止。")
            action = action_map['stop']
            hab_action_name = action_map.get(action, "stop")
            print(f"步骤 {step:03d} | 动作: {action!s:<12} -> {hab_action_name:12s}")
            obs = env.step(hab_action_name)
            last_hab_action = hab_action_name
            _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                          grid_map=grid_map, goal_grid=goal_grid,
                          navigator=navigator, rgb=rgb, depth_in=depth_in,
                          detections=detections, agent_heading_deg=heading_deg)
            metrics = env.get_metrics()
            print("\n=== Episode 结束 ===")
            print(f"Success: {metrics.get('success')}")
            print(f"SPL: {metrics.get('spl')}")
            print(f"Soft SPL: {metrics.get('soft_spl')}")
            print(f"Distance to Goal: {metrics.get('distance_to_goal')}")
            if perception.vlm_client:
                vlm = perception.vlm_client
                if vlm.call_count > 0:
                    print(f"[VLM] 本回合共 {vlm.call_count} 次调用，平均耗时 {vlm.total_time/vlm.call_count:.1f}s")
            break

        # --- 旋转模式：原地旋转探索（作为主循环的编号步数）---
        # 触发条件：① step=0 无前沿点  ② 所有前沿点均被黑名单覆盖
        if rotation_remaining > 0:
            # 上一帧做了旋转，检查当前帧是否发现了前沿点
            if len(frontiers) > 0 and (
                    not policy.blacklist_rotation_pending  # 非黑名单旋转，有前沿点即视为成功
                    or any(not policy._is_blacklisted(f) for f in frontiers)  # 黑名单旋转，需有可用前沿点
            ):
                print(f"[Main] 旋转后在 step={step} 发现前沿点，继续回合。")
                policy.blacklist_rotation_pending = False
                rotation_remaining = 0
                # 强制清空当前目标，让正常流程重新选点
                current_goal_grid = None
                steps_since_last_reselect = 0
                stuck_steps = 0  # 旋转期间位移≈0，退出时清零，避免误触锁定
                stuck_window_start_pos = None
                # 有前沿点了，跳出旋转块继续正常流程
            else:
                rotation_remaining -= 1
                if rotation_remaining == 0:
                    if policy.blacklist_rotation_pending:
                        # 黑名单旋转一周后仍未发现新前沿点 → 执行原清空逻辑
                        should_continue = policy.blacklist_rotation_done()
                        if not should_continue:
                            break
                        # 清空黑名单后强制下一轮重选前沿点，跳过本轮导航
                        current_goal_grid = None
                        steps_since_last_reselect = 0
                        stuck_steps = 0  # 旋转期间位移≈0，退出时清零
                        stuck_window_start_pos = None
                        # 保存为视频
                        _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                                      grid_map=grid_map, goal_grid=goal_grid,
                                      navigator=navigator, rgb=rgb, depth_in=depth_in,
                                      detections=detections, agent_heading_deg=heading_deg)
                        continue
                    else:
                        print("[Main] 旋转360度后仍未发现前沿点，终止本回合。")
                        policy.exploration_complete = True
                        break
                else:
                    # 继续旋转：强制 turn_right，跳过导航逻辑
                    action = action_map['turn_right']
                    hab_action_name = action_map.get(action, "stop")
                    print(f"步骤 {step:03d} | 动作: {action!s:<12} -> {hab_action_name:12s} | 旋转探索中")
                    obs = env.step(hab_action_name)
                    last_hab_action = hab_action_name
                    # 旋转步也渲染可视化帧
                    _rgb_rot = obs["rgb"][:, :, :3]
                    _depth_rot = obs["depth"]
                    if _depth_rot.ndim == 3 and _depth_rot.shape[2] == 1:
                        _depth_rot = _depth_rot.squeeze(2)
                    # 保存为视频
                    _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                                  grid_map=grid_map, goal_grid=goal_grid,
                                  navigator=navigator, rgb=_rgb_rot, depth_in=_depth_rot,
                                  detections=detections, agent_heading_deg=heading_deg)
                continue
        elif step == 0 and len(frontiers) == 0:
            # 首次进入旋转模式（step=0 且无前沿点）
            print("[Main] 回合开始未发现前沿点，执行原地旋转尝试发现前沿点（最多360度）...")
            estimated_turn_deg = 30
            max_turns = int(360 / estimated_turn_deg) + 4
            rotation_remaining = max_turns - 1  # 当前 step 先执行一次转向
            # 当前步强制 turn_right，跳过导航逻辑
            action = action_map['turn_right']
            hab_action_name = action_map.get(action, "stop")
            print(f"步骤 {step:03d} | 动作: {action!s:<12} -> {hab_action_name:12s} | 旋转探索中")
            obs = env.step(hab_action_name)
            last_hab_action = hab_action_name
            # 旋转步也渲染可视化帧
            _rgb_rot = obs["rgb"][:, :, :3]
            _depth_rot = obs["depth"]
            if _depth_rot.ndim == 3 and _depth_rot.shape[2] == 1:
                _depth_rot = _depth_rot.squeeze(2)
            # 保存为视频
            _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                          grid_map=grid_map, goal_grid=goal_grid,
                          navigator=navigator, rgb=_rgb_rot, depth_in=_depth_rot,
                          detections=detections, agent_heading_deg=heading_deg)
            continue

        # 目标持久化 + 每步目标检测优先级
        # 规则：每一步先检查地图上是否已出现目标类别；若已出现，立即重选并切换到目标点
        need_reselect = False
        target_on_map = False
        if policy.goal_category is not None and prompts is not None:
            goal_channel_idx = policy._get_target_channel_index(policy.goal_category, prompts)
            if 0 <= goal_channel_idx < grid_map.shape[0]:
                target_on_map = policy.is_target_on_map(grid_map[goal_channel_idx])

        # ── 高置信度帧内检测：发现后锁定，不受帧间抖动影响 ──
        # 目标未上图时，首次检测到高置信度目标即锁定为持久点，后续每步复用
        # 目标上图后自动失效，被黑名单/卡住/到达清除后重新检测新点
        high_conf_goal_grid = None
        if cfg['policy'].get('high_conf_nav_enabled', True) and policy.goal_category is not None:
            # 目标上图 → 清除高置信度持久点，后续由地图目标接管
            if target_on_map and high_conf_persistent_grid is not None:
                high_conf_persistent_grid = None
            # 复用已锁定的高置信度点，不再每帧重新计算反投影
            elif not target_on_map and high_conf_persistent_grid is not None:
                high_conf_goal_grid = high_conf_persistent_grid
            # 尚未锁定 → 检测当前帧是否有高置信度目标
            elif not target_on_map:
                _hcn_thresh = cfg['policy'].get('high_conf_nav_threshold', 0.7)
                _best_det = None
                _best_score = 0.0
                for _det in detections:
                    if _det['label'].lower() == policy.goal_category.lower() and _det['score'] > _hcn_thresh:
                        if _det['score'] > _best_score:
                            _best_score = _det['score']
                            _best_det = _det
                if _best_det is not None:
                    _box = _best_det['box']  # [x1, y1, x2, y2]
                    _cx = (_box[0] + _box[2]) / 2.0
                    _cy = (_box[1] + _box[3]) / 2.0
                    _img_h, _img_w = rgb.shape[:2]
                    _fov_deg = cfg['simulator'].get('fov', 90)
                    _focal = (_img_w / 2.0) / np.tan(np.deg2rad(_fov_deg / 2.0))
                    _xc = (_img_w - 1.0) / 2.0
                    _zc = (_img_h - 1.0) / 2.0
                    _max_d = mapper.args.depth_max  # 米
                    # 相机坐标系: x=右, y=前, z=上
                    _x_cam = (_cx - _xc) / _focal * _max_d
                    _y_cam = _max_d
                    _z_cam = (_zc - _cy) / _focal * _max_d
                    # 俯仰旋转（通常 eve_angle ≈ 0）
                    _elev = np.deg2rad(eve_angle)
                    _x_rot = _x_cam
                    _y_rot = _y_cam * np.cos(_elev) - _z_cam * np.sin(_elev)
                    # 航向旋转到世界坐标系
                    _theta = np.deg2rad(heading_deg)
                    _wx = _x_rot * np.sin(_theta) + _y_rot * np.cos(_theta) + cp[0]
                    _wy = -_x_rot * np.cos(_theta) + _y_rot * np.sin(_theta) + cp[1]
                    # 转为栅格坐标
                    _gc = int(np.clip(_wx * 100.0 / mapper.map_resolution, 0, mapper.map_dim - 1))
                    _gr = int(np.clip(_wy * 100.0 / mapper.map_resolution, 0, mapper.map_dim - 1))
                    # 若目标栅格是障碍物，沿射线从 agent 方向回退到最近的自由栅格
                    if grid_map[0][_gr, _gc] > 0.5:
                        _steps = max(abs(_gc - cur_c), abs(_gr - cur_r))
                        if _steps > 0:
                            for _s in range(_steps, 0, -1):
                                _t = _s / _steps
                                _tr = int(cur_r + _t * (_gr - cur_r))
                                _tc = int(cur_c + _t * (_gc - cur_c))
                                if 0 <= _tr < mapper.map_dim and 0 <= _tc < mapper.map_dim:
                                    if grid_map[0][_tr, _tc] <= 0.5:
                                        _gr, _gc = _tr, _tc
                                        break
                    high_conf_goal_grid = np.array([_gr, _gc])
                    high_conf_persistent_grid = high_conf_goal_grid.copy()  # 锁定：后续帧复用此点
                    print(f"[Main] ⚡ 高置信度帧内检测 ({_best_det['label']}, conf={_best_score:.3f}) → 锁定导航目标 ({_gr},{_gc})")

        # 高置信度帧内检测：目标未上图时，直接覆盖当前目标点，但不跳过后续任何逻辑
        if high_conf_goal_grid is not None and not target_on_map:
            # 判断是否真的是"新"目标点（与旧点不同），若是则清零旧目标的检测计数器
            _is_new_goal = (current_goal_grid is None or
                            np.linalg.norm(np.array(high_conf_goal_grid) - np.array(current_goal_grid)) > 1.0)
            current_goal_grid = high_conf_goal_grid
            if _is_new_goal:
                stuck_steps = 0
                stuck_window_start_pos = None
                navigator.replan_count = 0
                steps_since_last_reselect = 0

        # 保底点旋转验证期间，跳过所有重选/黑名单逻辑，由旋转处理器接管后续
        if fallback_rotation_remaining > 0:
            pass
        elif target_on_map:
            need_reselect = True
            # 即使目标在地图上，如果反复 replan 说明当前点不可达，加入黑名单
            if navigator.replan_count > 3 and current_goal_grid is not None:
                print(f"[Main] 🚫 目标已在地图上但 replan_count={navigator.replan_count}，当前点不可达，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "目标点")
                stuck_steps = 0
                stuck_window_start_pos = None
            # 位移卡住检测：目标已在地图上但物理无法到达，直接结束回合
            if stuck_steps >= stuck_threshold_steps:
                print(f"[Main] 🚫 目标已在地图上但连续 {stuck_steps} 步无法移动，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "目标点")
                stuck_steps = 0
                stuck_window_start_pos = None
        elif policy.fallback_goal_active and navigator.replan_count > 3 and current_goal_grid is not None:
            # 保底点不可达，加入黑名单触发重新选择
            print(f"[Main] 🚫 保底点 replan_count={navigator.replan_count}，当前点不可达，加入黑名单")
            policy.add_to_blacklist(current_goal_grid, "保底点")
            stuck_steps = 0
            stuck_window_start_pos = None
            need_reselect = True
        elif policy.fallback_goal_active and stuck_steps >= stuck_threshold_steps and current_goal_grid is not None:
            # 位移卡住检测：保底点连续多步无法移动，加入黑名单
            print(f"[Main] 🚫 保底点连续 {stuck_steps} 步无法移动，加入黑名单")
            policy.add_to_blacklist(current_goal_grid, "保底点")
            stuck_steps = 0
            stuck_window_start_pos = None
            need_reselect = True
        elif policy.fallback_goal_active and current_goal_grid is not None and fallback_rotation_remaining == 0:
            # 保底模式：检查是否已到达保底点 → 原地旋转验证目标是否存在
            # 注意: fallback_rotation_remaining == 0 防止旋转期间重复触发导致无限循环
            dist_to_goal_grid = np.linalg.norm(np.array([cur_r, cur_c]) - current_goal_grid)
            if dist_to_goal_grid < fallback_reached_radius_grid:
                print(f"[Main] 🔄 已到达保底点（距离 {dist_to_goal_grid * mapper.map_res:.2f} m），开始原地旋转验证目标...")
                estimated_turn_deg = 30
                fallback_rotation_remaining = int(360 / estimated_turn_deg) + 4
                fallback_seen_during_rotation = False
                # 卡住检测清零
                stuck_steps = 0
                stuck_window_start_pos = None
                # 不触发 need_reselect，让旋转处理器接管
            else:
                # 尚未到达保底点，继续导航（不触发重选）
                pass
        elif current_goal_grid is None:
            # 首次选择
            need_reselect = True
        elif steps_since_last_reselect >= frontier_reselect_interval:
            # 已追踪25步，重新评估
            need_reselect = True
        elif stuck_steps >= stuck_threshold_steps:
            # 连续多步位移极小 → 当前前沿点/目标点/保底点不可达，加入对应黑名单后强制重选
            if policy.fallback_goal_active:
                print(f"[Main] 🚫 保底点连续 {stuck_steps} 步无法移动，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "保底点")
            elif target_on_map:
                print(f"[Main] 🚫 目标点连续 {stuck_steps} 步无法移动，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "目标点")
            else:
                print(f"[Main] 🚫 前沿点连续 {stuck_steps} 步无法移动，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "前沿点")
            need_reselect = True
            stuck_steps = 0
            stuck_window_start_pos = None
        else:
            # 检查是否已到达目标附近
            dist_to_goal_grid = np.linalg.norm(np.array([cur_r, cur_c]) - current_goal_grid)
            if dist_to_goal_grid < goal_reached_radius_grid:
                # 已到达，加入黑名单避免反复访问
                print(f"[Main] 🚫 已到达前沿点附近（距离 {dist_to_goal_grid * mapper.map_res:.2f} m），加入黑名单避免重复选择")
                if high_conf_persistent_grid is not None and current_goal_grid is not None and np.array_equal(current_goal_grid, high_conf_persistent_grid):
                    high_conf_persistent_grid = None  # 高置信度点被黑名单，清除以便重新检测
                policy.add_to_blacklist(current_goal_grid, "前沿点")
                need_reselect = True
                stuck_steps = 0
                stuck_window_start_pos = None
            elif navigator.replan_count > 3:
                # 规划失败，可能该点无法到达或有障碍物，加入黑名单
                if high_conf_persistent_grid is not None and current_goal_grid is not None and np.array_equal(current_goal_grid, high_conf_persistent_grid):
                    high_conf_persistent_grid = None  # 高置信度点不可达，清除以便重新检测
                print(f"[Main] 🚫 前沿点规划失败（replan_count={navigator.replan_count}），加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "前沿点")
                need_reselect = True
                stuck_steps = 0
                stuck_window_start_pos = None

        if need_reselect:
            goal_grid = policy.select_goal(
                grid_map,
                frontiers,
                [cur_r, cur_c],
                prompts,
                target_on_map=target_on_map,
            )
            current_goal_grid = goal_grid
            # 重置计数
            steps_since_last_reselect = 0

            # 若 policy 判断所有前沿点均被黑名单覆盖并请求旋转，进入旋转模式
            if policy.blacklist_rotation_pending:
                print(f"[Main] 所有前沿点均在黑名单中，进入原地旋转尝试发现新前沿点...")
                estimated_turn_deg = 30
                max_turns = int(360 / estimated_turn_deg) + 4
                rotation_remaining = max_turns
                # 当前步直接进入旋转（不执行导航动作）
                action = action_map['turn_right']
                hab_action_name = action_map.get(action, "stop")
                print(f"步骤 {step:03d} | 动作: {action!s:<12} -> {hab_action_name:12s} | 黑名单旋转")
                obs = env.step(hab_action_name)
                last_hab_action = hab_action_name
                # 旋转步也渲染可视化帧
                _rgb_rot = obs["rgb"][:, :, :3]
                _depth_rot = obs["depth"]
                if _depth_rot.ndim == 3 and _depth_rot.shape[2] == 1:
                    _depth_rot = _depth_rot.squeeze(2)
                # 保存为视频
                _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                              grid_map=grid_map, goal_grid=goal_grid,
                              navigator=navigator, rgb=_rgb_rot, depth_in=_depth_rot,
                              detections=detections, agent_heading_deg=heading_deg)
                continue
        else:
            goal_grid = current_goal_grid
            # 累加计数
            steps_since_last_reselect += 1

        # 检测是否是新目标 (与上一步目标不同)
        new_goal = False
        if last_goal_grid is None or not np.array_equal(goal_grid, last_goal_grid):
            new_goal = True
            stuck_steps = 0  # 目标确实变了才重置卡住计数和 replan_count
            stuck_window_start_pos = None
            navigator.replan_count = 0
            steps_since_last_reselect = 0  # 新目标刚设上，重置重选间隔计数，避免下一步立刻被替换
        last_goal_grid = goal_grid

        # --- 保底点验证旋转：到达保底点后原地旋转一圈，确认目标是否实际存在 ---
        if fallback_rotation_remaining > 0:
            # 检查当前帧是否观察到目标
            if policy.goal_category is not None and prompts is not None:
                low_conf_idx = policy._get_target_channel_index(policy.goal_category, prompts)
                prompt_idx = low_conf_idx - 3
                if 0 <= low_conf_idx < grid_map.shape[0]:
                    seen_now = any(det.get("id") == prompt_idx for det in detections)
                    if seen_now:
                        fallback_seen_during_rotation = True
                        print(f"[Main] 👀 验证旋转中发现目标！")

            if fallback_seen_during_rotation:
                # 立即终止旋转，发 stop 结束回合，不等待整圈转完
                fallback_rotation_remaining = 0
                print(f"[Main] 🎯 保底点验证旋转中观察到目标，立即停止。")
                action = action_map['stop']
                hab_action_name = "stop"
                print(f"步骤 {step:03d} | 动作: stop (确认目标，立即停止)")
                obs = env.step(hab_action_name)
                last_hab_action = hab_action_name
                _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                              grid_map=grid_map, goal_grid=goal_grid,
                              navigator=navigator, rgb=rgb, depth_in=depth_in,
                              detections=detections, agent_heading_deg=heading_deg)
                # 不直接 break，以 continue 跳过后续导航逻辑，
                # 由下一轮循环顶部的 env.episode_over 检查统一收集指标并退出
                continue

            fallback_rotation_remaining -= 1

            if fallback_rotation_remaining > 0:
                # 继续旋转
                hab_action_name = "turn_right"
                print(f"步骤 {step:03d} | 动作: turn_right (保底点验证旋转, 剩余{fallback_rotation_remaining}步)")
                obs = env.step(hab_action_name)
                last_hab_action = hab_action_name
                # 卡住检测清零（旋转期间无前进位移）
                stuck_steps = 0
                stuck_window_start_pos = None
                # 保存为视频
                _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                              grid_map=grid_map, goal_grid=goal_grid,
                              navigator=navigator, rgb=rgb, depth_in=depth_in,
                              detections=detections, agent_heading_deg=heading_deg)
                continue
            else:
                # 旋转完成但未观察到目标（因为看到会立即停止，不会走到这里）
                print(f"[Main] 🚫 保底点 {current_goal_grid} 已到达但旋转一圈后未观察到目标，加入黑名单")
                policy.add_to_blacklist(current_goal_grid, "保底点")
                # 不设 fallback_goal_active=False，保底模式应继续选下一个保底点
                current_goal_grid = None
                # 保存为视频后跳过本轮导航，下一轮重选目标
                _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                              grid_map=grid_map, goal_grid=goal_grid,
                              navigator=navigator, rgb=rgb, depth_in=depth_in,
                              detections=detections, agent_heading_deg=heading_deg)
                continue

        # D. Navigation: L3MVN 原版局部策略
        # 构建 goal_map (将 policy 选出的 goal_grid 点设为 1)
        H, W = grid_map.shape[1], grid_map.shape[2]
        goal_map = np.zeros((H, W))
        gr, gc = int(goal_grid[0]), int(goal_grid[1])
        gr = min(max(0, gr), H - 1)
        gc = min(max(0, gc), W - 1)
        goal_map[gr, gc] = 1

        # 智能体位姿: x, y, heading 全部来自 mapper 内部的 global_pose
        # 保持与 Semantic_Mapping 地图投影使用同一套位姿，避免 heading 不一致导致转弯振荡
        # (与 L3MVN 原版一致: planner_pose = local_pose + origins)
        heading_deg = cp[2]
        planner_inputs = {
            'map_pred': grid_map[0],
            'exp_pred': grid_map[1],
            'goal': goal_map,
            'pose_pred': [cp[0], cp[1], heading_deg],
            'new_goal': new_goal,
            'found_goal': policy.exploration_complete,
        }

        nav_result = navigator.plan(planner_inputs)
        action = nav_result['action']
        clear_flag = nav_result['clear_flag']
        replan_timeout = nav_result.get('replan_timeout', False)
        # 更新俯仰角，下一步传给 mapper
        eve_angle = nav_result['eve_angle']

        # 碰撞超限 → 清空地图重建
        if clear_flag:
            print("[Navigation] 碰撞超限: 清空地图重建")
            mapper.reset_map()
            navigator.reset()
            policy.blacklist.clear()
            policy.goal_blacklist.clear()
            policy.blacklist_clear_count = 0
            policy.fallback_goal_active = False
            policy.fallback_goal_point = None
            policy.exploration_complete = False
            current_goal_grid = None
            steps_since_last_reselect = 0
            continue

        # replan 超限 → 直接停止
        if replan_timeout:
            print("[Navigation] replan 超限: 直接停止")
            action = action_map['stop']

        hab_action_name = action_map.get(action, "stop")

        current_metrics = env.get_metrics()
        dist_to_goal = current_metrics.get("distance_to_goal", -1.0)
        print(
            f"步骤 {step:03d} | 动作: {action!s:<12} -> {hab_action_name:12s}"
            f" | 检测数: {len(detections)} | Dist: {dist_to_goal:.2f}"
            f" | replan: {navigator.replan_count}"
        )

        # 执行动作
        obs = env.step(hab_action_name)

        # 记录上一步执行的动作名（用于卡住检测排除抬头/低头）
        last_hab_action = hab_action_name

        # E. Visualization: 使用 _render_frame 绘制当前画面并保存视频帧
        _render_frame(step=step, cur_r=cur_r, cur_c=cur_c,
                      grid_map=grid_map, goal_grid=goal_grid,
                      navigator=navigator, rgb=rgb, depth_in=depth_in,
                      detections=detections, agent_heading_deg=heading_deg)

        # 检查是否完成任务（放到写帧之后，避免最后一步画面被跳过）
        if env.episode_over:
            metrics = env.get_metrics()
            print("\n=== Episode 结束 ===")
            print(f"Success: {metrics.get('success')}")
            print(f"SPL: {metrics.get('spl')}")
            print(f"Soft SPL: {metrics.get('soft_spl')}")
            print(f"Distance to Goal: {metrics.get('distance_to_goal')}")
            if perception.vlm_client:
                vlm = perception.vlm_client
                if vlm.call_count > 0:
                    print(f"[VLM] 本回合共 {vlm.call_count} 次调用，平均耗时 {vlm.total_time/vlm.call_count:.1f}s")
            break

        # Policy 已判定到达目标 → 已强制发出 stop，由 env.episode_over 正确记录指标后退出

    # =======================================
    #                收尾和数据保存
    # =======================================

    # --- Save Final Semantic Map --- 保存最终语义地图
    if enable_visualization and 'grid_map' in locals():
        final_map = visualize_map(
            grid_map,
            agent_grid_pos=[cur_r, cur_c] if 'cur_r' in locals() and 'cur_c' in locals() else None,
            goal_grid_pos=goal_grid if 'goal_grid' in locals() else None,
            collision_map=navigator.collision_map if hasattr(navigator, 'collision_map') else None,
        )
        final_map_path = os.path.join(output_dir, f"semantic_map_final_ep_{selected_episode.episode_id}.png")
        cv2.imwrite(final_map_path, final_map)
        print(f"=== 最终语义地图已保存至: {os.path.abspath(final_map_path)} ===")

    # --- Cleanup --- 清理收尾工作
    if enable_visualization and video_writer is not None:
        if video_backend == "imageio":
            video_writer.close()
        else:
            video_writer.release()
        print(f"=== 实验结束。视频已保存至: {os.path.abspath(video_path)} ===")

    if metrics is None:
        metrics = env.get_metrics()

    return {
        'mode': 'single',
        'episode_id': str(selected_episode.episode_id),
        'success': float(metrics.get('success', 0.0) or 0.0),
        'spl': float(metrics.get('spl', 0.0) or 0.0),
        'soft_spl': float(metrics.get('soft_spl', 0.0) or 0.0),
    }

def main():
    # 主流程：读取配置 -> 初始化 Habitat Env -> 循环执行
    print("=== ACRE-ObjNav 系统初始化中 (Habitat-Lab Mode) ===")

    # =======================================
    #                初始化配置
    # =======================================

    # 加载配置文件
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        print(f"[错误] 未找到配置文件: {config_path}")
        return
        
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    hab_config = create_habitat_config(cfg)
    try:
        env = habitat.Env(config=hab_config)
    except Exception as e:
        print(f"[错误] 初始化 Habitat Env 失败。\n{e}")
        return

    if not env.episodes:
        print("[错误] 数据集中没有 episodes。")
        env.close()
        return

    # 输出目录（评测总控与单回合运行都共用）
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    task_cfg = cfg.get('task', {})
    evaluation_mode = bool(task_cfg.get('evaluation_mode', False))
    subprocess_eval = os.environ.get("ACRE_EVAL_SUBPROCESS", "0") == "1" # 子进程评测标志（内部使用环境变量传递，主进程不受影响）
    evaluation_episodes = int(task_cfg.get('evaluation_episodes', 0)) # 评测 episode 数量，<=0 表示全部

    # 评测总控：主进程负责编排 batch，子进程负责单回合执行
    if evaluation_mode and not subprocess_eval:
        total_episodes = len(env.episodes) # 数据集中的总 episode 数量
        selected_count = total_episodes if evaluation_episodes <= 0 else min(evaluation_episodes, total_episodes) # 实际参与评测的 episode 数量
        episode_indices = list(range(selected_count)) # 选择前 N 个 episode 进行评测，N 由 evaluation_episodes 决定
        print(f"[Eval] 任务集评测开关已开启，共选择 {selected_count}/{total_episodes} 个 episodes")
        env.close() # 评测总控不需要保持环境，立即关闭释放资源(主进程只负责编排，不执行 episode)
        cv2.destroyAllWindows() # 关闭所有 OpenCV 窗口，确保子进程环境干净
        summary = _run_evaluation_batches(cfg, episode_indices, output_dir) # 运行评测批次，获取汇总结果
        # 输出最终评测结果，如果没有成功的 episode 则指标均为 0，避免 NaN 或空列表导致的问题
        if len(summary.get('success', [])) > 0:
            vlm_avg_time = 0.0
            vlm_call_count = summary.get('vlm_call_count', 0)
            if vlm_call_count > 0:
                vlm_avg_time = summary['vlm_total_time'] / vlm_call_count
            result_payload = {
                'mode': 'evaluation',
                'episodes': summary['episodes'],
                'success_mean': float(np.mean(summary['success'])),
                'spl_mean': float(np.mean(summary['spl'])),
                'soft_spl_mean': float(np.mean(summary['soft_spl'])),
                'vlm_avg_response_time': round(vlm_avg_time, 3),
            }
        else:
            result_payload = {
                'mode': 'evaluation',
                'episodes': 0,
                'success_mean': 0.0,
                'spl_mean': 0.0,
                'soft_spl_mean': 0.0,
                'vlm_avg_response_time': 0.0,
            }
        print(f"[RESULT_JSON] {json.dumps(result_payload, ensure_ascii=False)}")
        return

    # 选择 episode 并在当前 Env 上运行单回合
    target_idx_override = os.environ.get("ACRE_EVAL_EPISODE_INDEX")
    target_idx = int(target_idx_override) if target_idx_override is not None else cfg['task'].get('episode_index', 0)
    selected_episode = env.episodes[target_idx % len(env.episodes)]
    # 直接在当前进程的环境中运行单回合，避免子进程开销，适合调试和单回合评测；评测模式下通过环境变量控制是否禁用可视化，避免资源问题
    result_payload = _run_single_episode_on_env(
        env,
        cfg,
        selected_episode,
        output_dir,
        force_disable_visualization=False,
    )
    print(f"[RESULT_JSON] {json.dumps(result_payload, ensure_ascii=False)}")
    
    env.close()
    cv2.destroyAllWindows()

# 运行主程序
if __name__ == "__main__":
    main()