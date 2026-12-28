# Fifth Implementation Plan — Multi-Source Dataset Deduplication & Merging

**Goal:** Safely audit, deduplicate (both exact and near-duplicate images), and merge the 4 dataset folders (`Data`, `Dataset`, `archive (5)`, and `Epic and CSCR hospital Dataset`) into a clean, leakage-free dataset for training and comparing 4 CNN models.

> **Safety Rule:** No original files will be deleted in place. We will first run a **dry-run audit** to report exact counts, and then write the clean, deduplicated dataset into a new directory (e.g., `Data_Clean/`) while keeping the 4 original folders untouched.

---

## Step 1: Folder & Class Schema Audit
- Scan all 4 folders (`Data`, `Dataset`, `archive (5)`, `Epic and CSCR hospital Dataset`) to map their subfolder names to the 4 canonical classes:
  - `glioma`
  - `meningioma`
  - `notumor`
  - `pituitary`
- Flag any non-image files, corrupted/unreadable images, or unexpected class/subfolder names before hashing.

---

## Step 2: Two-Stage Deduplication Pipeline

### Stage A — Exact Duplicate Detection (MD5 Hash)
- Load each image in RGB, resize/normalize or hash raw decoded pixel bytes using `hashlib.md5`.
- Any two images with an identical MD5 hash are **exact duplicates**; keep the first occurrence and record the rest.

### Stage B — Near-Duplicate Detection (Perceptual Hashing — `dHash`)
- Convert each image to grayscale and resize to `9 × 8` pixels.
- Compute a 64-bit **Difference Hash (`dHash`)** by comparing adjacent horizontal pixels.
- Compare hashes using **Hamming distance**:
  - Distance `0`: Identical structure (e.g., recompressed JPEG / PNG→JPG conversion).
  - Distance `1–4`: Near-duplicate (slight crop, brightness shift, or adjacent slice).
- Default threshold: **Hamming distance `<= 4`** (configurable via CLI `--threshold`).

---

## Step 3: Cross-Split Leakage Prevention
- Process **`Training`** images first and build the seen-hash registry.
- Process **`Testing`** images second:
  - Any test image matching a `Training` image (exact MD5 or `dHash <= threshold`) is **removed from `Testing`** so zero leaked images remain in the test set.
  - Any duplicate within `Testing` itself is also removed.

---

## Step 4: Dry-Run Audit Report (Before Copying/Removing Anything)
- Build a script `training/deduplicate_datasets.py` with `--dry-run` mode.
- Output a summary table & JSON report (`results/deduplication_report.json`) showing:
  - Total raw images per folder and per class.
  - Exact duplicates (MD5) found.
  - Near-duplicates (`dHash <= 4`) found.
  - Cross-split leaked images (`Testing` ↔ `Training`) found.
  - Final clean counts per class for `Training` and `Testing`.

---

## Step 5: Build Clean Dataset (`Data_Clean/`)
- After reviewing the dry-run numbers, run without `--dry-run` to copy only the unique, clean images into:
  - `Data_Clean/Training/{glioma, meningioma, notumor, pituitary}`
  - `Data_Clean/Testing/{glioma, meningioma, notumor, pituitary}`
- Update `config/settings.py` (`DATASET_DIR`) only after verifying `Data_Clean/` is balanced and ready.

---

## Step 6: Verification
- Re-run `training/data_preparation.py` on `Data_Clean/` to confirm 0 duplicates and clean train/val/test splits.
- Run `pytest` to ensure all existing unit tests continue to pass.

<!-- NeuroLens AI -->
