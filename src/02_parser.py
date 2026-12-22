import argparse
import json
import logging
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset"
RESULTS = ROOT / "results"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_MAP = {"car": 0, "van": 1, "bus": 2, "others": 3}
VAL_FRACTION = 0.2

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("parse")


def image_number(path):
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else None


def box_values(box):
    return float(box.get("left")), float(box.get("top")), float(box.get("width")), float(box.get("height"))


def is_ignored(target):
    if target.find("ignored") is not None:
        return True
    for element in (target, target.find("attribute")):
        if element is not None:
            for key, value in element.attrib.items():
                if "ignored" in key.lower() and value.strip().lower() not in ("", "0", "false", "no"):
                    return True
    return False


def frame_split(image):
    return "val" if zlib.crc32(image.stem.encode()) % 100 < VAL_FRACTION * 100 else "train"


def convert_xml(root, source_images, split_mode, stats, unknown, size_cache):
    if not source_images:
        return 0
    ordered = sorted(source_images, key=lambda p: (image_number(p) is None, image_number(p), p.name))
    lookup = {}
    for path in ordered:
        number = image_number(path)
        if number is not None:
            lookup.setdefault(number, path)

    folder = source_images[0].parent
    if folder not in size_cache:
        with Image.open(source_images[0]) as image:
            size_cache[folder] = image.size
    img_w, img_h = size_cache[folder]

    ignored_regions = []
    for region in root.findall("ignored_region"):
        for box in region.findall("box"):
            values = box_values(box)
            if values:
                left, top, width, height = values
                ignored_regions.append((left, top, left + width, top + height))
    if ignored_regions:
        stats["xml_files_with_ignored_regions"] += 1
        stats["ignored_regions_total"] += len(ignored_regions)

    converted = 0
    for frame_index, frame in enumerate(root.iter("frame")):
        stats["frames_total"] += 1
        frame_id = frame.get("id") if (frame.get("id") or "").isdigit() else frame.get("num")
        image = lookup.get(int(frame_id)) if frame_id and str(frame_id).isdigit() else None
        if image is None and (frame.get("num") or "").isdigit():
            image = lookup.get(int(frame.get("num")))
        if image is None and frame_index < len(ordered):
            image = ordered[frame_index]
        if image is None:
            stats["frames_missing_image"] += 1
            continue

        split = split_mode or frame_split(image)
        target_list = frame.find("target_list")
        targets = target_list.findall("target") if target_list is not None else []
        if not targets:
            stats["frames_empty_target_list"] += 1

        lines = []
        for target in targets:
            stats["targets_total"] += 1
            if is_ignored(target):
                stats["targets_ignored"] += 1
                continue
            box = target.find("box")
            values = box_values(box) if box is not None else None
            if values is None:
                stats["targets_invalid_box"] += 1
                continue
            left, top, width, height = values
            if width <= 0 or height <= 0:
                stats["targets_invalid_box"] += 1
                continue
            center_x, center_y = left + width / 2, top + height / 2
            if any(x1 <= center_x <= x2 and y1 <= center_y <= y2 for x1, y1, x2, y2 in ignored_regions):
                stats["targets_in_ignored_region"] += 1
                continue

            attribute = target.find("attribute")
            vehicle_type = ((attribute.get("vehicle_type") if attribute is not None else None) or "").strip().lower()
            if vehicle_type not in CLASS_MAP:
                unknown[vehicle_type or "<brak vehicle_type>"] += 1
                stats["targets_unknown_vehicle_type"] += 1
                vehicle_type = "others"

            x1, y1 = max(0.0, min(left, img_w)), max(0.0, min(top, img_h))
            x2, y2 = max(0.0, min(left + width, img_w)), max(0.0, min(top + height, img_h))
            box_w, box_h = x2 - x1, y2 - y1
            if box_w <= 0 or box_h <= 0:
                stats["targets_invalid_box"] += 1
                continue
            lines.append(f"{CLASS_MAP[vehicle_type]} {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} {box_w / img_w:.6f} {box_h / img_h:.6f}")
            stats[f"class_{vehicle_type}"] += 1
            stats[f"split_{split}_class_{vehicle_type}"] += 1

        if not lines:
            stats["frames_skipped_empty"] += 1
            continue

        uid = f"{image.parent.name}_{image.stem}"
        dst_image = OUT / "images" / split / f"{uid}{image.suffix.lower()}"
        dst_label = OUT / "labels" / split / f"{uid}.txt"
        try:
            os.link(image, dst_image)
        except OSError:
            shutil.copy2(image, dst_image)
        dst_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        converted += 1
        stats[f"split_{split}_frames"] += 1
    return converted


def main():
    parser = argparse.ArgumentParser(description="XML to YOLO converter")
    parser.add_argument("--raw-dir", default=None)
    args = parser.parse_args()

    if args.raw_dir is None:
        ready = all(list((OUT / "labels" / split).glob("*.txt")) and list((OUT / "images" / split).glob("*")) for split in ("train", "val"))
        if ready:
            counts = {split: len(list((OUT / "labels" / split).glob("*.txt"))) for split in ("train", "val")}
            log.info("Dataset in YOLO format already exists: train=%d, val=%d", counts["train"], counts["val"])
            return 0
        log.error("No --raw-dir provided and dataset not found in %s", OUT)
        return 1

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = (ROOT / raw_dir).resolve()
    if not raw_dir.is_dir():
        log.error("Raw data directory not found: %s", raw_dir)
        return 1

    xml_files = []
    for path in sorted(raw_dir.rglob("*.xml")):
        root = ET.parse(str(path)).getroot()
        if root.find("frame") is not None:
            xml_files.append((path, root))
    images_by_folder = {}
    for path in raw_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMG_EXT:
            images_by_folder.setdefault(path.parent.name, []).append(path)
    if not xml_files or not images_by_folder:
        log.error("No XML files or images found in raw data directory: %s", raw_dir)
        return 1

    test_xmls = [(path, root) for path, root in xml_files if "test" in str(path).lower()]
    use_folder_split = bool(test_xmls and len(test_xmls) < len(xml_files) and any(target.find("box") is not None for _, root in test_xmls for target in root.iter("target")))

    for split in ("train", "val"):
        for kind in ("images", "labels"):
            folder = OUT / kind / split
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    unknown = Counter()
    size_cache = {}
    start_time = time.time()
    for index, (xml_path, root) in enumerate(xml_files, start=1):
        source_images = images_by_folder.get(root.get("name") or xml_path.stem) or images_by_folder.get(xml_path.stem, [])
        split_mode = ("val" if "test" in str(xml_path).lower() else "train") if use_folder_split else None
        converted = convert_xml(root, source_images, split_mode, stats, unknown, size_cache)
        if index % 10 == 0 or index == len(xml_files):
            objects = sum(stats[f"class_{name}"] for name in CLASS_MAP)
            log.info("[%d/%d] %s: %d frames | %d objects in total", index, len(xml_files), xml_path.name, converted, objects)

    report = {
        "class_map": CLASS_MAP,
        "unknown_class_fallback": "others",
        "output_dir": OUT.relative_to(ROOT).as_posix(),
        "counters": dict(stats),
        "unknown_vehicle_type_values": dict(unknown),
        "elapsed_s": round(time.time() - start_time, 2),
    }
    (RESULTS / "parse_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    image_counts = {split: len(list((OUT / "images" / split).glob("*"))) for split in ("train", "val")}
    label_counts = {split: len(list((OUT / "labels" / split).glob("*.txt"))) for split in ("train", "val")}
    log.info("Frames: train=%d, val=%d | labels: train=%d, val=%d", image_counts["train"], image_counts["val"], label_counts["train"], label_counts["val"])
    log.info("Ignored: empty frames=%d, missing image=%d, ignored=%d, ignored region=%d",
             stats["frames_skipped_empty"], stats["frames_missing_image"], stats["targets_ignored"], stats["targets_in_ignored_region"])
    log.info("Classes: car=%d, van=%d, bus=%d, others=%d", stats["class_car"], stats["class_van"], stats["class_bus"], stats["class_others"])
    return 0 if image_counts == label_counts and all(image_counts.values()) else 1


if __name__ == "__main__":
    main()
