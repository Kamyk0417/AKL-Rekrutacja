<<<<<<< HEAD
#bbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
=======
#aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
>>>>>>> test

import json
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
EDA = ROOT / "eda"
CLASSES = {0: "car", 1: "van", 2: "bus", 3: "others"}
COLORS = {0: (0, 200, 0), 1: (0, 140, 255), 2: (255, 80, 0), 3: (200, 0, 200)}
SPLITS = ("train", "val")
KAGGLE_DATASET = "bratjay/ua-detrac-orig"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("eda")


def dataset_ready():
    for split in SPLITS:
        images = list((DATASET / "images" / split).glob("*.jpg"))
        labels = list((DATASET / "labels" / split).glob("*.txt"))
        if not images or not labels:
            return False
    return True


def download_dataset():

    import kagglehub

    log.info("Dataset not found in dataset/ - downloading...")
    raw_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    log.info("Downloaded to: %s", raw_dir)
    log.info("Converting XML annotations to YOLO format...")
    convert_script = Path(__file__).with_name("02_parser.py")
    result = subprocess.run([sys.executable, str(convert_script), "--raw-dir", str(raw_dir)])
    if result.returncode != 0:
        log.error("Error occurred while converting XML to YOLO format.")
        return 1
    return 0


def get_image_size():
    first_image = sorted((DATASET / "images" / "train").glob("*.jpg"))[0]
    with Image.open(first_image) as image:
        return image.size


def read_labels(label_files, width, height):
    rows = []
    per_frame = []
    for label_file in label_files:
        boxes_in_file = 0
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            cls = int(parts[0])
            _, _, box_w, box_h = map(float, parts[1:])
            w = box_w * width
            h = box_h * height
            rows.append((cls, w, h, w * h))
            boxes_in_file += 1
        if boxes_in_file > 0:
            per_frame.append(boxes_in_file)
    boxes = pd.DataFrame(rows, columns=["cls", "width", "height", "area"])
    return boxes, per_frame


def describe(values):
    return {
        "count": int(len(values)),
        "mean": round(float(np.mean(values)), 3),
        "std": round(float(np.std(values)), 3),
        "min": round(float(np.min(values)), 3),
        "p25": round(float(np.percentile(values, 25)), 3),
        "median": round(float(np.median(values)), 3),
        "p75": round(float(np.percentile(values, 75)), 3),
        "max": round(float(np.max(values)), 3),
    }


def save_class_distribution(boxes):
    total = len(boxes)
    rows = []
    for cls, name in CLASSES.items():
        count = int((boxes["cls"] == cls).sum())
        percentage = round(100 * count / total, 4) if total else 0
        rows.append({"class": name, "objects": count, "percentage": percentage})
    table = pd.DataFrame(rows)
    table.to_csv(EDA / "class_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(table["class"], table["objects"])
    ax.set_yscale("log")
    ax.set(title="Class distribution (log scale)", xlabel="Class", ylabel="Number of objects (log)")
    for bar, value in zip(bars, table["objects"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(EDA / "class_distribution.png", dpi=300)
    plt.close(fig)


def save_bbox_statistics(boxes):
    rows = []
    groups = [("ALL", boxes)]
    for cls, name in CLASSES.items():
        groups.append((name, boxes[boxes["cls"] == cls]))
    for name, group in groups:
        for metric in ("width", "height", "area"):
            values = group[metric].to_numpy()
            row = {"class": name, "metric": metric}
            row.update(describe(values))
            rows.append(row)
    pd.DataFrame(rows).to_csv(EDA / "bbox_statistics.csv", index=False)


def save_bbox_distributions(boxes):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if len(boxes) > 0:
        areas = boxes["area"].to_numpy()
        bins = np.logspace(np.log10(max(float(areas.min()), 1.0)), np.log10(float(areas.max())), 50)
        for cls, name in CLASSES.items():
            group = boxes[boxes["cls"] == cls]
            axes[0].hist(group["area"], bins=bins, histtype="step", linewidth=2, label=name)
            sample = group.sample(5000, random_state=0) if len(group) > 5000 else group
            axes[1].scatter(sample["width"], sample["height"], s=1, alpha=0.15, label=name)
        axes[0].set(xscale="log", yscale="log", title="Class distribution of bounding box areas", xlabel="Bounding box area [px^2] (log)", ylabel="Number of objects (log)")
        axes[1].set(xscale="log", yscale="log", title="Width vs height of bounding boxes", xlabel="Width [px] (log)", ylabel="Height [px] (log)")
        axes[1].set_xlim(left=1)
        axes[1].set_ylim(bottom=1)
        axes[0].legend()
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(EDA / "bbox_distributions.png", dpi=300)
    plt.close(fig)


def save_objects_per_frame(per_frame):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(per_frame, bins=40)
    ax.set(title="Number of objects per frame", xlabel="Objects per frame", ylabel="Number of frames")
    fig.tight_layout()
    fig.savefig(EDA / "objects_per_frame.png", dpi=300)
    plt.close(fig)


def save_sample_annotations(label_files):
    step = max(1, len(label_files) // 4)
    chosen = [p for p in label_files[::step][:4] if p.read_text(encoding="utf-8").strip()]
    if not chosen:
        return
    cols = min(2, len(chosen))
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, (ax, label_file) in enumerate(zip(axes, chosen), start=1):
        split = label_file.parent.name
        image = cv2.imread(str(DATASET / "images" / split / f"{label_file.stem}.jpg"))
        if image is None:
            ax.axis("off")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = COLORS.get(cls, (255, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, CLASSES.get(cls, str(cls)), (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        ax.imshow(image)
        ax.set_title(f"Example {i} ({split})")
        ax.axis("off")
    for ax in axes[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Example annotated elements from the dataset", fontsize=14)
    fig.tight_layout()
    fig.savefig(EDA / "sample_annotations.png", dpi=150)
    plt.close(fig)


def main():
    if not dataset_ready():
        download_dataset()
    EDA.mkdir(parents=True, exist_ok=True)

    label_files = []
    splits = {}
    for split in SPLITS:
        split_files = sorted((DATASET / "labels" / split).glob("*.txt"))
        splits[split] = len(split_files)
        label_files.extend(split_files)

    width, height = get_image_size()
    log.info("Label files: %d | resolution: %dx%d", len(label_files), width, height)

    boxes, per_frame = read_labels(label_files, width, height)
    total_objects = len(boxes)
    class_counts = {name: int((boxes["cls"] == cls).sum()) for cls, name in CLASSES.items()}

    save_class_distribution(boxes)
    save_bbox_statistics(boxes)
    save_bbox_distributions(boxes)
    save_objects_per_frame(per_frame)
    save_sample_annotations(label_files)

    summary = {
        "dataset_dir": DATASET.relative_to(ROOT).as_posix(),
        "frames": len(label_files),
        "frames_with_targets": len(per_frame),
        "splits": splits,
        "objects": total_objects,
        "class_counts": class_counts,
    }
    (EDA / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Frames: %d | objects: %d | splits: %s", summary["frames"], total_objects, splits)
    log.info("Classes: %s", class_counts)
    log.info("EDA Results: %s", DATASET.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    main()
