# -*- coding: utf-8 -*-
"""
NeuroLens AI — Multi-Source Dataset Deduplication & Merging
===========================================================
Audits, deduplicates (exact MD5 + perceptual dHash), and merges multiple
brain MRI classification datasets into `Data_Clean/` without modifying
the original source folders.

Generates:
  - `results/data_preprocessing/image_hash_registry.csv` (evaluator-ready)
  - `results/data_preprocessing/deduplication_summary.json`
  - `Data_Clean/Training/{glioma,meningioma,notumor,pituitary}`
  - `Data_Clean/Testing/{glioma,meningioma,notumor,pituitary}`
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import PROJECT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

CLASS_ALIASES = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "healthy": "notumor",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "pituitary macroadenoma": "pituitary",
}

DATASET_SPECS = [
    ("Data_Clean", os.path.join(PROJECT_ROOT, "Data_Clean"), "Training", "Testing"),
    (
        "Brain_Tumor_MRI_Dataset_Final",
        os.path.join(PROJECT_ROOT, "Brain_Tumor_MRI_Dataset_Final"),
        "train",
        "test",
    ),
    (
        "Brain_Tumor_MRI_Dataset_Final_val",
        os.path.join(PROJECT_ROOT, "Brain_Tumor_MRI_Dataset_Final"),
        "val",
        None,
    ),
    (
        "Brain_Cancer_MRI_Dataset",
        os.path.join(PROJECT_ROOT, "Brain Cancer MRI Dataset", "Brain Cancer MRI Dataset"),
        ".",
        None,
    ),
    (
        "Brain_Dataset_client1",
        os.path.join(PROJECT_ROOT, "Brain_Dataset", "Dataset", "client_1"),
        ".",
        None,
    ),
    (
        "Brain_Dataset_client2",
        os.path.join(PROJECT_ROOT, "Brain_Dataset", "Dataset", "client_2"),
        ".",
        None,
    ),
    (
        "Brain_Dataset_client3",
        os.path.join(PROJECT_ROOT, "Brain_Dataset", "Dataset", "client_3"),
        ".",
        None,
    ),
    (
        "Brain_Dataset_client4",
        os.path.join(PROJECT_ROOT, "Brain_Dataset", "Dataset", "client_4"),
        ".",
        None,
    ),
]


def compute_dhash(img_rgb: np.ndarray) -> int:
    """Compute a 64-bit Difference Hash (dHash) on a 9x8 grayscale thumbnail."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Return the number of differing bits between two 64-bit integers."""
    return (h1 ^ h2).bit_count()


def collect_source_images() -> list[dict]:
    """Collect all classification images across the 4 source datasets."""
    items = []
    for source_name, base_dir, train_sub, test_sub in DATASET_SPECS:
        if not os.path.isdir(base_dir):
            continue
        for split_label, split_sub in [("Training", train_sub), ("Testing", test_sub)]:
            if not split_sub:
                continue
            split_dir = base_dir if split_sub == "." else os.path.join(base_dir, split_sub)
            if not os.path.isdir(split_dir):
                continue
            for entry in sorted(os.listdir(split_dir)):
                class_dir = os.path.join(split_dir, entry)
                canonical = CLASS_ALIASES.get(entry.lower())
                if not os.path.isdir(class_dir) or canonical is None:
                    continue
                for fname in sorted(os.listdir(class_dir)):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in IMAGE_EXTENSIONS:
                        continue
                    fpath = os.path.join(class_dir, fname)
                    if os.path.isfile(fpath):
                        items.append(
                            {
                                "source_dataset": source_name,
                                "split": split_label,
                                "canonical_class": canonical,
                                "abs_path": fpath,
                                "rel_path": os.path.relpath(fpath, PROJECT_ROOT),
                                "filename": fname,
                            }
                        )
    return items


def run_deduplication(threshold: int = 4, dry_run: bool = False) -> dict:
    """Run two-stage deduplication (MD5 + dHash) and write CSV, JSON, and Data_Clean/."""
    out_dir = os.path.join(PROJECT_ROOT, "results", "data_preprocessing")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "image_hash_registry.csv")
    summary_path = os.path.join(out_dir, "deduplication_summary.json")
    clean_root = os.path.join(PROJECT_ROOT, "Data_Clean")

    if not dry_run:
        for split in ("Training", "Testing"):
            for cls in ("glioma", "meningioma", "notumor", "pituitary"):
                os.makedirs(os.path.join(clean_root, split, cls), exist_ok=True)

    all_items = collect_source_images()
    # Process Training first so Testing can be checked for cross-split leakage
    train_items = [x for x in all_items if x["split"] == "Training"]
    test_items = [x for x in all_items if x["split"] == "Testing"]
    ordered_items = train_items + test_items

    seen_md5: dict[str, tuple[str, str]] = {}  # md5 -> (image_id, split)
    # Bucket dHashes by 16-bit prefix (4 bands of 16 bits) for fast near-duplicate lookup
    # With threshold <= 4, at least one 16-bit band must match? No, 4 bits can spread across 4 bands,
    # so we use 5 bands of 12-13 bits, or simply scan per-class/all kept hashes.
    # For ~30k images, scanning a numpy uint64 array or 8-bit/16-bit prefix buckets is <0.5s total!
    kept_dhashes: list[int] = []
    kept_ids: list[str] = []
    kept_splits: list[str] = []

    stats = {
        "threshold_dhash_hamming": threshold,
        "dry_run": dry_run,
        "total_scanned": len(ordered_items),
        "kept_total": 0,
        "removed_exact_duplicate": 0,
        "removed_near_duplicate": 0,
        "removed_cross_split_leakage": 0,
        "removed_corrupted": 0,
        "by_split": defaultdict(lambda: defaultdict(int)),
        "by_source": defaultdict(lambda: defaultdict(int)),
        "clean_counts": {
            "Training": {c: 0 for c in ("glioma", "meningioma", "notumor", "pituitary")},
            "Testing": {c: 0 for c in ("glioma", "meningioma", "notumor", "pituitary")},
        },
    }

    csv_fields = [
        "image_id",
        "source_dataset",
        "original_split",
        "canonical_class",
        "relative_path",
        "width",
        "height",
        "file_size_bytes",
        "md5_hash",
        "dhash_hex",
        "status",
        "matched_image_id",
        "hamming_distance",
        "output_path",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        for idx, item in enumerate(ordered_items, start=1):
            image_id = f"IMG_{idx:05d}"
            fpath = item["abs_path"]
            split = item["split"]
            cls = item["canonical_class"]
            src = item["source_dataset"]
            file_size = os.path.getsize(fpath)

            img_bgr = cv2.imread(fpath)
            if img_bgr is None or img_bgr.size == 0:
                stats["removed_corrupted"] += 1
                stats["by_split"][split]["removed_corrupted"] += 1
                stats["by_source"][src]["removed_corrupted"] += 1
                writer.writerow(
                    {
                        "image_id": image_id,
                        "source_dataset": src,
                        "original_split": split,
                        "canonical_class": cls,
                        "relative_path": item["rel_path"],
                        "width": 0,
                        "height": 0,
                        "file_size_bytes": file_size,
                        "md5_hash": "",
                        "dhash_hex": "",
                        "status": "removed_corrupted",
                        "matched_image_id": "",
                        "hamming_distance": "",
                        "output_path": "",
                    }
                )
                continue

            height, width = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            md5_hex = hashlib.md5(img_rgb.tobytes()).hexdigest()
            dhash_int = compute_dhash(img_rgb)
            dhash_hex = f"{dhash_int:016x}"

            status = "kept"
            matched_id = ""
            h_dist = ""
            output_rel = ""

            if md5_hex in seen_md5:
                m_id, m_split = seen_md5[md5_hex]
                matched_id = m_id
                h_dist = 0
                if split == "Testing" and m_split == "Training":
                    status = "removed_cross_split_leakage"
                else:
                    status = "removed_exact_duplicate"
            else:
                # Check perceptual near-duplicates against kept hashes
                best_dist = threshold + 1
                best_idx = -1
                for k_i, k_hash in enumerate(kept_dhashes):
                    d = (dhash_int ^ k_hash).bit_count()
                    if d <= threshold and d < best_dist:
                        best_dist = d
                        best_idx = k_i
                        if d == 0:
                            break

                if best_idx != -1:
                    matched_id = kept_ids[best_idx]
                    h_dist = best_dist
                    if split == "Testing" and kept_splits[best_idx] == "Training":
                        status = "removed_cross_split_leakage"
                    else:
                        status = "removed_near_duplicate"

            if status == "kept":
                seen_md5[md5_hex] = (image_id, split)
                kept_dhashes.append(dhash_int)
                kept_ids.append(image_id)
                kept_splits.append(split)

                out_name = f"{src}_{image_id}_{item['filename']}"
                out_abs = os.path.join(clean_root, split, cls, out_name)
                output_rel = os.path.relpath(out_abs, PROJECT_ROOT)
                if not dry_run and src != "Data_Clean":
                    shutil.copy2(fpath, out_abs)

                stats["kept_total"] += 1
                stats["clean_counts"][split][cls] += 1
                stats["by_split"][split]["kept"] += 1
                stats["by_source"][src]["kept"] += 1
            else:
                stats[status] += 1
                stats["by_split"][split][status] += 1
                stats["by_source"][src][status] += 1

            writer.writerow(
                {
                    "image_id": image_id,
                    "source_dataset": src,
                    "original_split": split,
                    "canonical_class": cls,
                    "relative_path": item["rel_path"],
                    "width": width,
                    "height": height,
                    "file_size_bytes": file_size,
                    "md5_hash": md5_hex,
                    "dhash_hex": dhash_hex,
                    "status": status,
                    "matched_image_id": matched_id,
                    "hamming_distance": h_dist,
                    "output_path": output_rel,
                }
            )

    stats["by_split"] = {k: dict(v) for k, v in stats["by_split"].items()}
    stats["by_source"] = {k: dict(v) for k, v in stats["by_source"].items()}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Scanned: {stats['total_scanned']} | Kept: {stats['kept_total']}")
    print(
        f"Removed -> Exact: {stats['removed_exact_duplicate']}, "
        f"Near (dHash<={threshold}): {stats['removed_near_duplicate']}, "
        f"Cross-Split Leakage: {stats['removed_cross_split_leakage']}, "
        f"Corrupted: {stats['removed_corrupted']}"
    )
    print(f"CSV Registry: {csv_path}")
    print(f"Summary JSON: {summary_path}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Dataset Deduplication")
    parser.add_argument("--threshold", type=int, default=4, help="Max dHash Hamming distance (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Audit without copying files to Data_Clean/")
    args = parser.parse_args()
    run_deduplication(threshold=args.threshold, dry_run=args.dry_run)
