from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
YAML_PATH = ROOT / "configs" / "data.yaml"
NAMES = {0: "car", 1: "van", 2: "bus", 3: "others"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("prepare_yaml")


def check_split(split: str) -> None:
    img_dir, lbl_dir = DATA / "images" / split, DATA / "labels" / split
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"No {split} directory found")
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    labels = sorted(lbl_dir.glob("*.txt"))
    if not images or not labels or len(images) != len(labels):
        raise ValueError(f"{split}: {len(images)} images vs {len(labels)} labels")
    if {p.stem for p in images} != {p.stem for p in labels}:
        raise ValueError(f"{split}: image and label names don't match")
    step = max(1, len(labels) // 300)
    for label in labels[::step][:300]:
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{label.name}: invalid line: {line!r}")
            cls, *coords = parts
            if int(cls) not in NAMES or any(not 0.0 <= float(v) <= 1.0 for v in coords):
                raise ValueError(f"{label.name}: invalid label: {line!r}")
    log.info("%s: %d images / %d labels", split, len(images), len(labels))


def main() -> int:
    try:
        check_split("train")
        check_split("val")
    except Exception as exc:
        log.error("Validation failed: %s", exc)
        return 1
    cfg = {"path": DATA.relative_to(ROOT).as_posix(), "train": "images/train", "val": "images/val", "number_of_classes": len(NAMES), "names": NAMES}
    YAML_PATH.parent.mkdir(parents=True, exist_ok=True)
    YAML_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log.info("Saved %s (path: %s)", YAML_PATH.relative_to(ROOT), cfg["path"])
    return 0


if __name__ == "__main__":
    main()
