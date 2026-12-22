"""Step 7: Detection on test_single_1.png and test_single_2.png with trained YOLOv8n and YOLOv8m."""

import os
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ["test_single_1.png", "test_single_2.png"]
RUNS = ROOT / "runs" / "compare"
OUT = ROOT / "results" / "single"
MODELS = ["yolov8n", "yolov8m"]
CONF = 0.25


def best_weights(key):
    for name in ("best.pt", "last.pt"):
        path = RUNS / key / "weights" / name
        if path.exists():
            return path
    return None


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "0" if torch.cuda.is_available() else "cpu"

    for key in MODELS:
        weights = best_weights(key)
        if weights is None:
            print(f"{key}: no trained weights in {RUNS / key / 'weights'} (run 04_train_compare.py first)")
            continue
        model = YOLO(str(weights))
        for name in IMAGES:
            image = ROOT / name
            if not image.exists():
                print(f"Missing image: {name}")
                continue
            result = model.predict(source=str(image), imgsz=640, conf=CONF, device=device, verbose=False)[0]
            print(f"\n{key} | {name} | detections: {len(result.boxes)}")
            for box in result.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                print(f"  {model.names[cls]:8s} conf={float(box.conf[0]):.3f} box=({x1}, {y1}, {x2}, {y2})")
            out_path = OUT / f"{Path(name).stem}_{key}.png"
            result.save(filename=str(out_path))
            print(f"  saved: {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
