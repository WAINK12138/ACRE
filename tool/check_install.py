"""Check the HM3D ObjectNav installation without calling the LLM or VLM."""

import argparse
from pathlib import Path

import habitat
import torch
import yaml
from ultralytics import FastSAM, YOLO

from main import create_habitat_config


def require_file(path):
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty file: {path}")


def check_dataset(dataset):
    if not dataset.episodes:
        raise SystemExit("No episodes found. Check val/val.json.gz and val/content/.")
    scenes = {Path(ep.scene_id) for ep in dataset.episodes}
    for config in {ep.scene_dataset_config for ep in dataset.episodes}:
        require_file(config)
    for scene in sorted(scenes):
        require_file(scene)
        require_file(scene.with_suffix(".navmesh"))
        for suffix in (".semantic.glb", ".semantic.txt"):
            require_file(scene.with_suffix("").with_suffix(suffix))
    print(f"Found {len(dataset.episodes)} episodes in {len(scenes)} scenes.")


def render_and_predict(config, dataset, cfg):
    device = cfg["simulator"]["gpu_device_id"]
    if not torch.cuda.is_available() or device >= torch.cuda.device_count():
        raise SystemExit(f"CUDA device {device} unavailable. Check nvidia-smi and PyTorch.")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    with habitat.Env(config=config, dataset=dataset) as env:
        env.episodes = [dataset.episodes[0]]
        obs = env.reset()
        print(f"RGB {obs['rgb'].shape}, depth {obs['depth'].shape}")
        if not env.sim.pathfinder.is_loaded:
            raise SystemExit("Habitat could not load the NavMesh.")
        bgr = obs["rgb"][:, :, ::-1].copy()
    for model, key in ((YOLO, "yolo11_weights"), (FastSAM, "fastsam_weights")):
        weights = cfg["mapping"][key]
        model(weights).predict(bgr, device=device, verbose=False, save=False)
        print(f"Inference OK: {weights}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true",
                        help="Render one RGB-D frame and run YOLO11 and FastSAM on the GPU.")
    args = parser.parse_args()
    require_file("config.yaml")
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    for key in ("yolo11_weights", "fastsam_weights"):
        require_file(cfg["mapping"][key])
    require_file(cfg["task"]["dataset_path"])
    config = create_habitat_config(cfg)
    ds = config.habitat.dataset
    dataset = habitat.make_dataset(ds.type, config=ds)
    check_dataset(dataset)
    if args.render:
        render_and_predict(config, dataset, cfg)
    print("ACRE installation check passed.")


if __name__ == "__main__":
    main()
