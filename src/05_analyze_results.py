import json
import logging
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RES = ROOT / "results"
RUNS = ROOT / "runs" / "compare"
NAMES = {0: "car", 1: "van", 2: "bus", 3: "others"}
COLORS = {0: (0, 200, 0), 1: (0, 140, 255), 2: (255, 80, 0), 3: (200, 0, 200)}
LABELS = {"yolov8n": "YOLOv8n", "yolov8m": "YOLOv8m"}
MODELS = ["yolov8n", "yolov8m"]

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("analyze")


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def save_plot(fig, name, dpi=300, **kwargs):
    for folder in (RES, RUNS):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / name, dpi=dpi, **kwargs)
    plt.close(fig)
    return RES / name


def load():
    comp = RES / "comparison.csv"
    if not comp.exists():
        raise FileNotFoundError("Missing results/comparison.csv - run src/04_train_compare.py first.")
    df = pd.read_csv(comp)
    df["model"] = df["model"].astype(str)
    meta_path = RES / "training_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return df, meta


def ordered_models(values):
    return [m for m in MODELS if m in values] + [m for m in values if m not in MODELS]


def model_weights(key, meta):
    path = resolve(meta["models"][key]["best_weights"])
    if path.exists():
        return path
    for name in ("best.pt", "last.pt"):
        path = RUNS / key / "weights" / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No weights found for {key}")


def plot_curves(df, meta):
    histories = {}
    for key in MODELS:
        if key not in df["model"].values:
            continue
        path = RUNS / key / "results.csv"
        meta_path = resolve(meta["models"][key]["train_results_csv"])
        if meta_path.exists():
            path = meta_path
        if path.exists():
            hist = pd.read_csv(path)
            hist.columns = [c.strip() for c in hist.columns]
            if "epoch" not in hist.columns:
                hist["epoch"] = np.arange(1, len(hist) + 1)
            histories[key] = hist
    if not histories:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, loss in enumerate(("box_loss", "cls_loss", "dfl_loss")):
        for j, split in enumerate(("train", "val")):
            ax = axes[j, i]
            column = f"{split}/{loss}"
            for key, hist in histories.items():
                if column in hist.columns:
                    ax.plot(hist["epoch"], hist[column], label=LABELS.get(key, key))
            ax.set(title=column, xlabel="epoch", ylabel="loss")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle("Learning curves: YOLOv8n vs YOLOv8m (loss vs epoch)", fontsize=15)
    fig.tight_layout()
    return save_plot(fig, "learning_curves.png")


def plot_metrics(df):
    metrics = [("map50", "mAP50"), ("map50_95", "mAP50-95"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-score")]
    models = ordered_models(df["model"].unique())
    subset = df.set_index("model").loc[models]
    x, width = np.arange(len(metrics)), 0.36
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, key in enumerate(models):
        values = [float(subset.loc[key, column]) for column, _ in metrics]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width, label=LABELS.get(key, key))
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=x, xticklabels=[label for _, label in metrics], ylim=(0, 1.05), ylabel="Metric value", title="Detection metrics comparison on validation set")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return save_plot(fig, "metrics_comparison.png")


def plot_latency(df):
    models = ordered_models(df["model"].unique())
    subset = df.set_index("model").loc[models].reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, row in subset.iterrows():
        key = str(row["model"])
        label = f"{LABELS.get(key, key)}: {float(row['inference_latency_ms']):.1f} ms, {float(row['fps']):.1f} FPS, mAP50={float(row['map50']):.3f}, {float(row['model_size_mb']):.1f} MB"
        ax.scatter(row["inference_latency_ms"], row["map50_95"], s=180 + 12 * float(row["model_size_mb"]),
                   alpha=0.85, edgecolor="black", zorder=3, label=label)
    xs, ys = subset["inference_latency_ms"].astype(float), subset["map50_95"].astype(float)
    xpad, ypad = max(0.1, (xs.max() - xs.min()) * 0.3), max(0.01, (ys.max() - ys.min()) * 0.4)
    ax.set(xlabel="GPU inference latency [ms / image] (batch=1)", ylabel="mAP50-95", title="Trade-off: accuracy (mAP50-95) vs latency (ms/image)")
    ax.set_xlim(max(0, xs.min() - xpad), xs.max() + xpad)
    ax.set_ylim(max(0, ys.min() - ypad), min(1.0, ys.max() + ypad))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.tight_layout()
    return save_plot(fig, "map_vs_latency.png", bbox_inches="tight")


def plot_per_class():
    path = RES / "per_class_metrics.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path)
    classes = [c for c in ("car", "van", "bus", "others") if c in data["class_name"].values]
    if not classes:
        return None
    models = [m for m in MODELS if m in data["model"].values]
    x, width = np.arange(len(classes)), 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, key in enumerate(models):
        subset = data[data["model"] == key].set_index("class_name")
        values = [float(subset.loc[c, "mAP50-95"]) if c in subset.index and pd.notna(subset.loc[c, "mAP50-95"]) else 0.0 for c in classes]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width, label=LABELS.get(key, key))
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=x, xticklabels=classes, ylabel="mAP50-95", title="Per-class metric: mAP50-95 (YOLOv8n vs YOLOv8m)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return save_plot(fig, "per_class_map.png")


def select_images(n=6):
    images = sorted(p for p in (DATA / "images" / "val").glob("*") if p.is_file())
    if not images:
        return []
    chosen = []
    for i in sorted({int(round(x)) for x in np.linspace(0, len(images) - 1, min(len(images), n * 20))}):
        label = DATA / "labels" / "val" / f"{images[i].stem}.txt"
        if label.exists() and label.read_text(encoding="utf-8").strip():
            chosen.append(images[i])
        if len(chosen) >= n:
            break
    return chosen


def draw_gt(image, label):
    out = image.copy()
    h, w = out.shape[:2]
    for line in (label.read_text(encoding="utf-8").splitlines() if label.exists() else []):
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1, y1, x2, y2 = int((xc - bw / 2) * w), int((yc - bh / 2) * h), int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        color = COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, NAMES.get(cls, str(cls)), (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def plot_predictions(df, meta):
    from ultralytics import YOLO

    images = select_images(6)
    if not images:
        return RES / "predictions_comparison.png"
    device = "0" if torch.cuda.is_available() else "cpu"
    models = [m for m in MODELS if m in df["model"].values]
    rows = [("Ground truth", None)] + [(LABELS.get(m, m), m) for m in models]
    fig, axes = plt.subplots(len(rows), len(images), figsize=(4 * len(images), 2.7 * len(rows)))
    if len(images) == 1:
        axes = np.asarray(axes).reshape(len(rows), 1)

    def row_label(ax, text):
        ax.annotate(text, xy=(0, 0.5), xycoords="axes fraction", xytext=(-0.02, 0.5), textcoords="axes fraction",
                    rotation=90, va="center", ha="right", fontsize=10)

    for j, path in enumerate(images):
        image = np.asarray(Image.open(path).convert("RGB"))
        axes[0, j].imshow(draw_gt(image, DATA / "labels" / "val" / f"{path.stem}.txt"))
        axes[0, j].set_title(path.stem, fontsize=7)
        axes[0, j].axis("off")
    row_label(axes[0, 0], "Ground truth")
    for i, (label, key) in enumerate(rows[1:], 1):
        model = YOLO(str(model_weights(str(key), meta)))
        for j, path in enumerate(images):
            plotted = model.predict(source=str(path), imgsz=640, conf=0.25, iou=0.7, device=device, verbose=False)[0].plot()
            axes[i, j].imshow(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB))
            axes[i, j].axis("off")
        row_label(axes[i, 0], label)
    fig.suptitle("Prediction inspection: Ground truth vs YOLOv8n vs YOLOv8m (conf=0.25)", fontsize=14)
    fig.tight_layout()
    return save_plot(fig, "predictions_comparison.png", dpi=130)


def plot_confusions(df, meta):
    mats = {}
    for key in MODELS:
        if key not in df["model"].values:
            continue
        path = RES / f"confusion_matrix_{key}.csv"
        try:
            meta_path = resolve(meta["models"][key]["confusion_matrix_csv"])
            if meta_path.exists():
                path = meta_path
        except (KeyError, TypeError):
            pass
        if path.exists():
            mats[key] = pd.read_csv(path, index_col=0)
    if not mats:
        return None, {}
    fig, axes = plt.subplots(1, len(mats), figsize=(7 * len(mats), 5.5))
    axes = np.atleast_1d(axes)
    confusions = {}
    for ax, (key, mat) in zip(axes, mats.items()):
        classes = [str(c) for c in mat.columns if str(c) != "background" and str(c) in mat.index]
        subset = mat.loc[classes, classes].to_numpy(float)
        sums = subset.sum(axis=1, keepdims=True)
        norm = np.divide(subset, sums, out=np.zeros_like(subset), where=sums > 0)
        sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=classes, yticklabels=classes, cbar=False, ax=ax, annot_kws={"fontsize": 8})
        ax.set(title=f"{LABELS.get(key, key)} – class confusions\n(row-normalized, no background)", xlabel="Prediction", ylabel="Ground truth (GT)")
        arr = mat.to_numpy(float)
        row_sums = arr.sum(axis=1)
        pairs = []
        for i, true in enumerate(mat.index):
            if str(true) == "background":
                continue
            for j, pred in enumerate(mat.columns):
                if i != j and str(pred) != "background" and arr[i, j] > 0:
                    pairs.append((arr[i, j], arr[i, j] / row_sums[i] if row_sums[i] else 0.0, true, pred))
        pairs.sort(key=lambda item: (-item[0], -item[1]))
        confusions[key] = [f"`{t}` → `{p}`: {int(round(c))} cases ({r * 100:.1f}% of row)" for c, r, t, p in pairs[:4]] or ["no clear class confusions"]
    fig.tight_layout()
    return save_plot(fig, "confusion_matrices_comparison.png"), confusions


def write_readme(df, meta, cm_path, confusions):
    lines = ["# Results: YOLOv8n vs YOLOv8m on UA-DETRAC", "", "File generated automatically by `src/05_analyze_results.py`.", "", "## Comparison table", ""]
    if (RES / "comparison.md").exists():
        lines.append("\n".join(line for line in (RES / "comparison.md").read_text(encoding="utf-8").splitlines() if not line.startswith("# ")))
    rows = {str(row["model"]): row for _, row in df.iterrows()}
    n, m = rows.get("yolov8n"), rows.get("yolov8m")
    if n is not None and m is not None:
        mn, mm = float(n["map50_95"]), float(m["map50_95"])
        lat_n, lat_m = float(n["inference_latency_ms"]), float(m["inference_latency_ms"])
        size_n, size_m = float(n["model_size_mb"]), float(m["model_size_mb"])
        lines += [
            "", "## Summary", "",
            f"- **Accuracy:** YOLOv8m mAP50-95 = **{mm:.4f}** vs **{mn:.4f}** for YOLOv8n (difference **{(mm - mn) * 100:+.2f} pp**); mAP50: {float(m['map50']):.4f} vs {float(n['map50']):.4f}.",
            f"- **Speed:** YOLOv8n **{lat_n:.3f} ms/image** ({float(n['fps']):.1f} FPS) vs YOLOv8m **{lat_m:.3f} ms/image** ({float(m['fps']):.1f} FPS).",
            f"- **Size:** YOLOv8m **{size_m:.2f} MB** vs **{size_n:.2f} MB** (**{size_m / size_n:.2f}×** larger), parameters: {float(m.get('params_M', 0)):.2f} M vs {float(n.get('params_M', 0)):.2f} M.",
            f"- **Precision / Recall / F1:** YOLOv8m P={float(m['precision']):.4f}, R={float(m['recall']):.4f}, F1={float(m['f1_score']):.4f}; YOLOv8n P={float(n['precision']):.4f}, R={float(n['recall']):.4f}, F1={float(n['f1_score']):.4f}.",
        ]
        pc_path = RES / "per_class_metrics.csv"
        if pc_path.exists():
            try:
                pc = pd.read_csv(pc_path)
                p_n = pc[pc["model"] == "yolov8n"].set_index("class_name")["mAP50-95"]
                p_m = pc[pc["model"] == "yolov8m"].set_index("class_name")["mAP50-95"]
                parts = [f"`{c}`: {float(p_m[c]):.3f} vs {float(p_n[c]):.3f}" for c in ("car", "van", "bus", "others") if c in p_n.index and c in p_m.index]
                if parts:
                    lines.append("- **mAP50-95 per class (YOLOv8m vs YOLOv8n):** " + "; ".join(parts) + ".")
            except Exception:
                pass
        if mm > mn:
            lines.append("- **Model choice:** YOLOv8n – edge AI, lower latency and smaller size; YOLOv8m – accuracy for offline/GPU server analysis.")
        else:
            lines.append(f"- **Model choice:** in this run **YOLOv8n** gives a better cost/quality trade-off (higher mAP50-95: {mn:.4f} vs {mm:.4f}, smaller and faster).")
    lines += ["", "## Plots", "", "- `learning_curves.png`, `metrics_comparison.png`, `map_vs_latency.png`, `per_class_map.png`, `predictions_comparison.png`"]
    if cm_path is not None:
        lines[-1] += ", `confusion_matrices_comparison.png`"
    lines += ["- Plots are saved in `results/` and `runs/compare/`.", ""]
    if confusions:
        lines += ["## Error analysis (most common class confusions)", ""]
        for key, items in confusions.items():
            lines += [f"**{LABELS.get(key, key)}:**"] + [f"- {item}" for item in items] + [""]
        lines.append("The plot shows row-normalized class confusions (without `background`); full matrices with background are in `results/confusion_matrix_<model>.csv`.\n")
    subset = meta.get("subset")
    if subset:
        lines += ["## Dataset scope note", "",
                  f"Results come from a deterministic subset: **{subset.get('subset_size')}** (train: **{subset.get('train_images')}**, val: **{subset.get('val_images')}** images).\n"]
    hp = meta.get("hyperparameters", {})
    if hp:
        lines += ["## Training configuration", "",
                  f"- device: `{hp.get('device')}`, epochs: `{hp.get('epochs')}`, imgsz: `{hp.get('imgsz')}`, batch: `{hp.get('batch')}`, "
                  f"lr: `{hp.get('lr', hp.get('lr0'))}`, weight_decay: `{hp.get('weight_decay')}`, warmup_epochs: `{hp.get('warmup_epochs')}`, "
                  f"seed: `{hp.get('seed')}`, fraction: `{hp.get('fraction')}`, val_fraction: `{hp.get('val_fraction', 1.0)}`.\n"]
    (RES / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    RES.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    try:
        df, meta = load()
    except Exception as exc:
        log.error("%s", exc)
        return 1
    plot_curves(df, meta)
    plot_metrics(df)
    plot_latency(df)
    plot_per_class()
    plot_predictions(df, meta)
    cm_path, confusions = plot_confusions(df, meta)
    write_readme(df, meta, cm_path, confusions)
    log.info("Analysis finished: results/README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
