import argparse
import logging
import os
import sys
import time
from pathlib import Path

import wandb
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "configs" / "data.yaml"
DATA_YAML_FAST = ROOT / "configs" / "data_fast_subset.yaml"
RUNS = ROOT / "runs" / "sweep"
SWEEP_YAML = ROOT / "configs" / "wandb_sweep.yaml"
PROJECT = "Zadanie-rekrutacyjne"
SEED = 0

DEFAULTS = {
    "model": "yolov8n.pt",
    "epochs": 10,
    "imgsz": 416,
    "batch": 8,
    "lr": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("wandb_sweep")


def rel(path):
    path = Path(path)
    if path.is_absolute() and path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return path.as_posix()


def parse_args():
    p = argparse.ArgumentParser(description="Weights & Biases sweep for YOLOv8 hyperparameter tuning")
    p.add_argument("--sweep", action="store_true", help="Create a sweep from the YAML config and run an agent")
    p.add_argument("--sweep-config", default=str(SWEEP_YAML), help="Path to the sweep YAML config")
    p.add_argument("--count", type=int, default=10, help="Number of sweep trials to run")
    p.add_argument("--project", default=None, help="W&B project name (default: from sweep YAML or ua-detrac-yolov8)")
    p.add_argument("--entity", default=None, help="W&B entity (user/team); default from wandb account")
    p.add_argument("--data", default=None, help="Dataset YAML (default: data_fast_subset.yaml if it exists, else data.yaml)")
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
                   help="DataLoader workers (default: 0 on Windows to avoid spawn + CUDA DLL memory issues, 4 elsewhere)")
    p.add_argument("--model", default=None, help="Model weights (default: yolov8n.pt)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--warmup-epochs", type=float, default=None)
    return p.parse_args()


def log_history(results_csv):
    if not results_csv.exists():
        return
    import pandas as pd
    history = pd.read_csv(results_csv)
    history.columns = [name.strip() for name in history.columns]
    keys = {
        "train/box_loss": "epoch/train_box_loss",
        "train/cls_loss": "epoch/train_cls_loss",
        "train/dfl_loss": "epoch/train_dfl_loss",
        "val/box_loss": "epoch/val_box_loss",
        "val/cls_loss": "epoch/val_cls_loss",
        "val/dfl_loss": "epoch/val_dfl_loss",
        "metrics/mAP50(B)": "epoch/mAP50",
        "metrics/mAP50-95(B)": "epoch/mAP50-95",
    }
    for _, row in history.iterrows():
        values = {new: float(row[old]) for old, new in keys.items() if old in history.columns}
        wandb.log({"epoch": int(row.get("epoch", 0)), **values})


def train_trial(data_yaml, device, workers, overrides=None, project=PROJECT, entity=None):
    from ultralytics import YOLO

    config = dict(DEFAULTS)
    config["data"] = rel(data_yaml)
    if overrides:
        config.update(overrides)
    run = wandb.init(project=project, entity=entity, config=config, job_type="train")
    try:
        cfg = dict(wandb.config)
        model_name = str(cfg.get("model", DEFAULTS["model"]))
        if not model_name.endswith(".pt"):
            model_name = model_name + ".pt"
        run_name = f"{Path(model_name).stem}_{run.id}"
        log.info("Trial %s: model=%s epochs=%s imgsz=%s batch=%s lr=%s weight_decay=%s warmup_epochs=%s",
                 run.id, model_name, cfg.get("epochs"), cfg.get("imgsz"), cfg.get("batch"),
                 cfg.get("lr"), cfg.get("weight_decay"), cfg.get("warmup_epochs"))

        start_time = time.perf_counter()
        model = YOLO(model_name)
        model.train(
            data=rel(data_yaml),
            epochs=int(cfg.get("epochs", DEFAULTS["epochs"])),
            imgsz=int(cfg.get("imgsz", DEFAULTS["imgsz"])),
            batch=int(cfg.get("batch", DEFAULTS["batch"])),
            lr0=float(cfg.get("lr", DEFAULTS["lr"])),
            weight_decay=float(cfg.get("weight_decay", DEFAULTS["weight_decay"])),
            warmup_epochs=float(cfg.get("warmup_epochs", DEFAULTS["warmup_epochs"])),
            seed=SEED, deterministic=True, device=device, workers=workers,
            project=str(RUNS), name=run_name, exist_ok=True, plots=True, verbose=True,
        )
        train_time = time.perf_counter() - start_time
        run_dir = Path(model.trainer.save_dir)

        log_history(run_dir / "results.csv")

        best = run_dir / "weights" / "best.pt"
        if not best.exists():
            best = run_dir / "weights" / "last.pt"
        val_model = YOLO(str(best))
        val = val_model.val(
            data=rel(data_yaml), split="val", imgsz=int(cfg.get("imgsz", DEFAULTS["imgsz"])),
            batch=max(1, min(int(cfg.get("batch", DEFAULTS["batch"])), 16)),
            device=device, workers=workers, project=str(RUNS), name=f"{run_dir.name}_val",
            exist_ok=True, verbose=False,
        )
        box = val.box
        precision, recall = float(box.mp), float(box.mr)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        params = sum(p.numel() for p in val_model.model.parameters()) / 1e6

        result = {
            "val/mAP50": round(float(box.map50), 4),
            "val/mAP50-95": round(float(box.map), 4),
            "val/precision": round(precision, 4),
            "val/recall": round(recall, 4),
            "val/f1": round(f1, 4),
            "train/time_s": round(train_time, 2),
            "model/size_mb": round(best.stat().st_size / 1024**2, 2),
            "model/params_M": round(params, 2),
        }
        wandb.log(result)
        log.info("Trial %s: mAP50=%.4f mAP50-95=%.4f | train_time=%.1fs", run.id, result["val/mAP50"], result["val/mAP50-95"], train_time)
    except Exception:
        run.finish(exit_code=1)
        raise
    run.finish()
    return result


def run_sweep(args, data_yaml):
    sweep_config = yaml.safe_load(Path(args.sweep_config).read_text(encoding="utf-8"))
    yaml_project = sweep_config.pop("project", None)
    yaml_entity = sweep_config.pop("entity", None)
    project = args.project or yaml_project or PROJECT
    entity = args.entity or yaml_entity
    sweep_id = wandb.sweep(sweep=sweep_config, project=project, entity=entity)
    log.info("Created sweep %s in project %s", sweep_id, project)
    wandb.agent(
        sweep_id,
        function=lambda: train_trial(data_yaml, args.device, args.workers, project=project, entity=entity),
        count=args.count,
        project=project,
        entity=entity,
    )


def main():
    args = parse_args()
    os.chdir(ROOT)
    data_yaml = Path(args.data) if args.data else (DATA_YAML_FAST if DATA_YAML_FAST.exists() else DATA_YAML)
    if not data_yaml.exists():
        log.error("Dataset config not found: %s (run src/03_prepare_yaml.py first)", data_yaml)
        return 1
    log.info("Dataset config: %s", rel(data_yaml))

    if args.sweep:
        run_sweep(args, data_yaml)
        return 0

    overrides = {}
    for key in ("model", "epochs", "imgsz", "batch", "lr", "weight_decay", "warmup_epochs"):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    train_trial(data_yaml, args.device, args.workers, overrides=overrides, project=args.project or PROJECT, entity=args.entity)
    return 0


if __name__ == "__main__":
    main()
