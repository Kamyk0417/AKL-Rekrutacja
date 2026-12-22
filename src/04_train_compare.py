import argparse
import json
import logging
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
DATA_YAML = ROOT / "configs" / "data.yaml"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs" / "compare"
MODELS = {"yolov8n": "yolov8n.pt", "yolov8m": "yolov8m.pt"}
NAMES = {0: "car", 1: "van", 2: "bus", 3: "others"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULTS = {
    "epochs": 30,
    "imgsz": 416,
    "batch": 8,
    "lr": 0.001,
    "weight_decay": 0.0005,
    "warmup_epochs": 1.0,
    "subset_size": 5000,
    "models": "yolov8n,yolov8m",
}
SEED = 0

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("train_compare")


def rel(path):
    path = Path(path)
    if path.is_absolute() and path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return path.as_posix()


def parse_args():
    p = argparse.ArgumentParser(description="Train and compare YOLOv8 models")
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    p.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--models", default=DEFAULTS["models"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"], help="Learning rate")
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--warmup-epochs", "--warmup", dest="warmup_epochs", type=float, default=DEFAULTS["warmup_epochs"])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--val-fraction", type=float, default=1.0)
    p.add_argument("--subset-size", type=int, default=DEFAULTS["subset_size"])
    p.add_argument("--latency-samples", type=int, default=100)
    return p.parse_args()


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def make_subset(size):
    subset = ROOT / "dataset_fast"
    counts = {}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            folder = subset / kind / split
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
        images = list_images(DATASET / "images" / split)
        indexes = list(range(len(images))) if len(images) <= size else sorted({int(round(i)) for i in np.linspace(0, len(images) - 1, size)})
        count = 0
        for index in indexes:
            image = images[index]
            label = DATASET / "labels" / split / f"{image.stem}.txt"
            if label.exists():
                shutil.copy2(image, subset / "images" / split / image.name)
                shutil.copy2(label, subset / "labels" / split / label.name)
                count += 1
        counts[split] = count
    yaml_file = ROOT / "configs" / "data_fast_subset.yaml"
    config = {"path": rel(subset), "train": "images/train", "val": "images/val", "nc": len(NAMES), "names": NAMES}
    yaml_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log.info("Subset: %d elements (train=%d, val=%d)", size, counts["train"], counts["val"])
    info = {"subset_size": size, "train_images": counts["train"], "val_images": counts["val"], "subset_dir": rel(subset), "subset_yaml": rel(yaml_file)}
    return yaml_file, info


def select_latency_sample(n):
    images = list_images(DATASET / "images" / "val")
    return images if n >= len(images) else sorted(random.Random(0).sample(images, n))


def train_one(key, args, device, batch, data_yaml):

    run_dir = RUNS / key
    shutil.rmtree(run_dir, ignore_errors=True)
    log.info("Training %s: epochs=%d, batch=%d, imgsz=%d, lr=%g, weight_decay=%g, warmup_epochs=%g",
             key, args.epochs, batch, args.imgsz, args.lr, args.weight_decay, args.warmup_epochs)
    fraction = [args.fraction, args.val_fraction] if args.val_fraction != 1.0 else args.fraction
    start_time = time.perf_counter()
    YOLO(MODELS[key]).train(
        data=rel(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=batch,
        lr0=args.lr, weight_decay=args.weight_decay, warmup_epochs=args.warmup_epochs,
        seed=SEED, deterministic=True, device=device, workers=args.workers,
        fraction=fraction, project=str(RUNS), name=key, exist_ok=True, plots=True, verbose=True,
    )
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        best = run_dir / "weights" / "last.pt"
    return {"model": key, "weights_source": MODELS[key], "run_dir": str(run_dir), "best_weights": str(best), "train_time_s": round(time.perf_counter() - start_time, 2)}


def validate(info, args, device, data_yaml, sample):

    key = info["model"]
    best = Path(info["best_weights"])
    val_dir = RUNS / f"{key}_val"
    shutil.rmtree(val_dir, ignore_errors=True)
    fraction = [1.0, args.val_fraction] if args.val_fraction != 1.0 else 1.0
    batch = max(1, min(args.batch, 16))
    model = YOLO(rel(best))
    val = model.val(
        data=rel(data_yaml), split="val", imgsz=args.imgsz, batch=batch, device=device,
        workers=args.workers, fraction=fraction, project=str(RUNS), name=f"{key}_val",
        exist_ok=True, plots=True, verbose=False,
    )
    box = val.box

    precision, recall = float(box.mp), float(box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    labels = list(NAMES.values()) + ["background"]
    matrix = np.asarray(val.confusion_matrix.matrix, dtype=float)
    cm_csv = RESULTS / f"confusion_matrix_{key}.csv"
    pd.DataFrame(matrix, index=labels[:matrix.shape[0]], columns=labels[:matrix.shape[1]]).to_csv(cm_csv)

    per_class = []
    try:
        for i, class_index in enumerate(val.box.ap_class_index):
            class_id = int(class_index)
            per_class.append({"model": key, "class_id": class_id, "class_name": NAMES.get(class_id, str(class_id)),
                              "mAP50-95": round(float(val.box.maps[i]), 4), "mAP50": round(float(val.box.ap50[i]), 4)})
    except Exception:
        per_class = []
    if per_class:
        pc_path = RESULTS / "per_class_metrics.csv"
        if pc_path.exists():
            old = pd.read_csv(pc_path)
            old = old[old["model"] != key] if "model" in old.columns else old
            per_class = pd.concat([old, pd.DataFrame(per_class)], ignore_index=True)
        pd.DataFrame(per_class).to_csv(pc_path, index=False)

    inference = YOLO(rel(best))
    if sample:
        inference.predict([str(p) for p in sample[:5]], imgsz=args.imgsz, device=device, conf=0.25, verbose=False)
    use_cuda = str(device) != "cpu" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    for path in sample:
        inference.predict(str(path), imgsz=args.imgsz, device=device, conf=0.25, verbose=False)
    if use_cuda:
        torch.cuda.synchronize()
    latency = 1000.0 * (time.perf_counter() - start_time) / max(1, len(sample))
    fps = 1000.0 / latency if latency else 0.0
    size_mb = best.stat().st_size / 1024**2
    params = sum(p.numel() for p in inference.model.parameters()) / 1e6
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = round(float(get_flops(inference.model, imgsz=args.imgsz)), 2)
    except Exception:
        gflops = None
    res_csv = Path(info["run_dir"]) / "results.csv"
    epochs = len(pd.read_csv(res_csv)) if res_csv.exists() else None

    log.info("%s: mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f F1=%.4f | %.1f ms (%.1f FPS) | %.1f MB",
             key, box.map50, box.map, precision, recall, f1, latency, fps, size_mb)
    result = dict(info)
    result.update({
        "map50": round(float(box.map50), 4), "map50_95": round(float(box.map), 4),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1_score": round(f1, 4),
        "model_size_mb": round(size_mb, 2), "inference_latency_ms": round(latency, 3),
        "fps": round(fps, 2), "params_M": round(params, 2), "gflops": gflops,
        "epochs_trained": epochs, "best_weights": rel(best), "run_dir": rel(info["run_dir"]),
        "val_dir": rel(val_dir), "train_results_csv": rel(res_csv), "confusion_matrix_csv": rel(cm_csv),
        "device": str(device), "latency_sample_count": len(sample),
    })
    return result


def write_reports(rows, args, device, data_yaml, subset, sample, batch):
    columns = [
        "model", "weights_source", "map50", "map50_95", "precision", "recall", "f1_score",
        "train_time_s", "model_size_mb", "inference_latency_ms", "fps", "params_M", "gflops",
        "epochs_trained", "device", "latency_sample_count", "best_weights", "val_dir",
        "train_results_csv", "confusion_matrix_csv", "run_dir",
    ]
    pd.DataFrame(rows).reindex(columns=columns).to_csv(RESULTS / "comparison.csv", index=False)

    headers = ["Model", "mAP50", "mAP50-95", "Precision", "Recall", "F1", "Training Time [s]", "Size [MB]", "Latency [ms/image]", "FPS"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.1f} | {:.2f} | {:.3f} | {:.2f} |".format(
            row["model"], row["map50"], row["map50_95"], row["precision"], row["recall"], row["f1_score"],
            row["train_time_s"], row["model_size_mb"], row["inference_latency_ms"], row["fps"]))
    (RESULTS / "comparison.md").write_text("# Comparison YOLOv8n vs YOLOv8m (UA-DETRAC)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "data_yaml": rel(data_yaml), "subset": subset,
        "hyperparameters": {
            "data": rel(data_yaml), "epochs": args.epochs, "imgsz": args.imgsz, "batch": batch,
            "lr": args.lr, "weight_decay": args.weight_decay, "warmup_epochs": args.warmup_epochs,
            "seed": SEED, "deterministic": True, "device": str(device), "workers": args.workers,
            "fraction": args.fraction, "val_fraction": args.val_fraction, "project": rel(RUNS),
        },
        "latency_sample_images": [rel(p) for p in sample],
        "models": {row["model"]: row for row in rows},
    }
    (RESULTS / "training_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Saved results/comparison.csv, comparison.md, training_meta.json")


def main():
    args = parse_args()
    os.chdir(ROOT)
    device = args.device if torch.cuda.is_available() else "cpu"
    if not DATA_YAML.exists():
        log.error("No configs/data.yaml –  run src/03_prepare_yaml.py first.")
        return 1
    keys = [key.strip() for key in args.models.split(",") if key.strip()]
    for key in keys:
        if key not in MODELS:
            log.error("Unknown model in --models (available: %s)", list(MODELS))
            return 1

    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    sample = select_latency_sample(args.latency_samples)
    data_yaml, subset = make_subset(args.subset_size) if args.subset_size > 0 else (DATA_YAML, None)

    trained = [train_one(key, args, device, args.batch, data_yaml) for key in keys]
    rows = [validate(info, args, device, data_yaml, sample) for info in trained]
    write_reports(rows, args, device, data_yaml, subset, sample, args.batch)
    return 0


if __name__ == "__main__":
    main()
