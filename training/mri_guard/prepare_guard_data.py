
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import MRI_IMAGE_SIZE, PROJECT_ROOT, RANDOM_SEED

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def _list_images(folder: str) -> list[str]:
    files = []
    if not os.path.isdir(folder):
        return files
    for root, _, fnames in os.walk(folder):
        for fname in sorted(fnames):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                files.append(os.path.join(root, fname))
    return files


def _collect_positive_mri(data_clean_root: str) -> list[dict]:
    items = []
    for split in ("Training", "Testing"):
        split_dir = os.path.join(data_clean_root, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fpath in _list_images(cls_dir):
                items.append({
                    "abs_path": fpath,
                    "label": 1,
                    "class_name": "brain_mri",
                    "source": "Data_Clean",
                    "sub_category": cls,
                })
    return items


def _collect_intel_negatives(archive_root: str, target_total: int = 5500, seed: int = RANDOM_SEED) -> list[dict]:
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for sub in (
        os.path.join(archive_root, "seg_train", "seg_train"),
        os.path.join(archive_root, "seg_test", "seg_test"),
    ):
        if not os.path.isdir(sub):
            continue
        for cat in sorted(os.listdir(sub)):
            cat_dir = os.path.join(sub, cat)
            if os.path.isdir(cat_dir):
                by_cat[cat].extend(_list_images(cat_dir))

    cats = sorted(by_cat.keys())
    per_cat = target_total // max(1, len(cats))
    selected = []
    leftover = []
    for cat in cats:
        paths = by_cat[cat]
        rng.shuffle(paths)
        take = min(per_cat, len(paths))
        for p in paths[:take]:
            selected.append((cat, p))
        for p in paths[take:]:
            leftover.append((cat, p))

    if len(selected) < target_total and leftover:
        rng.shuffle(leftover)
        selected.extend(leftover[: target_total - len(selected)])

    return [
        {
            "abs_path": p,
            "label": 0,
            "class_name": "not_brain_mri",
            "source": "Intel_Archive5",
            "sub_category": cat,
        }
        for cat, p in selected
    ]


def _collect_modality_negatives(modality_root: str, per_modality: int = 500, seed: int = RANDOM_SEED) -> list[dict]:
    rng = random.Random(seed)
    items = []
                                 
    for mod in ("CT", "XRAY", "US"):
        mod_dir = os.path.join(modality_root, mod)
        if not os.path.isdir(mod_dir):
            continue
        paths = _list_images(mod_dir)
        rng.shuffle(paths)
        for p in paths[:per_modality]:
            items.append({
                "abs_path": p,
                "label": 0,
                "class_name": "not_brain_mri",
                "source": "Modality_Dataset",
                "sub_category": mod,
            })
    return items


def prepare_guard_dataset():
    data_clean_root = os.path.join(PROJECT_ROOT, "Data_Clean")
    archive_root = os.path.join(PROJECT_ROOT, "archive (5)")
    modality_root = os.path.join(PROJECT_ROOT, "archive (5)", "modality_dataset")
    if not os.path.isdir(modality_root):
        modality_root = os.path.join(PROJECT_ROOT, "modality_dataset")
    guard_root = os.path.join(PROJECT_ROOT, "Data_Guard")
    out_dir = os.path.join(PROJECT_ROOT, "results", "mri_guard")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.isdir(guard_root):
        shutil.rmtree(guard_root)

    for split in ("Training", "Validation", "Testing"):
        for cname in ("brain_mri", "not_brain_mri"):
            os.makedirs(os.path.join(guard_root, split, cname), exist_ok=True)

    raw_items = (
        _collect_positive_mri(data_clean_root)
        + _collect_intel_negatives(archive_root, target_total=5500)
        + _collect_modality_negatives(modality_root, per_modality=500)
    )

    seen_md5 = set()
    valid_by_strata = defaultdict(list)
    corrupted = 0
    duplicates = 0

    for item in raw_items:
        img_bgr = cv2.imread(item["abs_path"])
        if img_bgr is None or img_bgr.size == 0:
            corrupted += 1
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, MRI_IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        md5_hex = hashlib.md5(resized.tobytes()).hexdigest()
        if md5_hex in seen_md5:
            duplicates += 1
            continue
        seen_md5.add(md5_hex)
        item["md5"] = md5_hex
        strata_key = f"{item['class_name']}::{item['source']}::{item['sub_category']}"
        valid_by_strata[strata_key].append(item)

    rng = random.Random(RANDOM_SEED)
    registry_rows = []
    split_counts = {
        "Training": {"brain_mri": 0, "not_brain_mri": 0},
        "Validation": {"brain_mri": 0, "not_brain_mri": 0},
        "Testing": {"brain_mri": 0, "not_brain_mri": 0},
    }

    idx_counter = 0
    for strata_key in sorted(valid_by_strata.keys()):
        group = valid_by_strata[strata_key]
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))

        for i, item in enumerate(group):
            idx_counter += 1
            if i < n_train:
                split = "Training"
            elif i < n_train + n_val:
                split = "Validation"
            else:
                split = "Testing"

            fname = f"GUARD_{idx_counter:05d}_{item['source']}_{os.path.basename(item['abs_path'])}"
            dst = os.path.join(guard_root, split, item["class_name"], fname)
            shutil.copy2(item["abs_path"], dst)

            split_counts[split][item["class_name"]] += 1
            registry_rows.append({
                "image_id": f"GUARD_{idx_counter:05d}",
                "split": split,
                "label": item["label"],
                "class_name": item["class_name"],
                "source": item["source"],
                "sub_category": item["sub_category"],
                "md5_hash": item["md5"],
                "source_path": os.path.relpath(item["abs_path"], PROJECT_ROOT),
                "output_path": os.path.relpath(dst, PROJECT_ROOT),
            })

    csv_path = os.path.join(out_dir, "guard_split_registry.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id", "split", "label", "class_name", "source",
                "sub_category", "md5_hash", "source_path", "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(registry_rows)

    summary = {
        "total_valid_images": len(registry_rows),
        "removed_corrupted": corrupted,
        "removed_duplicates": duplicates,
        "split_counts": split_counts,
    }
    summary_path = os.path.join(out_dir, "guard_data_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Total Valid: {len(registry_rows)} | Corrupted: {corrupted} | Duplicates: {duplicates}")
    print("Split Counts:", json.dumps(split_counts, indent=2))
    print(f"Registry CSV: {csv_path}")


if __name__ == "__main__":
    prepare_guard_dataset()

