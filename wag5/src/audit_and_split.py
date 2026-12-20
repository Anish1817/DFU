"""
Data audit, MD5 deduplication, and random 70/15/15 split generator for wag5.
Uses the split protocol from Sections 3.1 and 3.2 of the DFU-MambaKAN paper (BioMedInformatics 2026):
- Exact MD5 hash deduplication (removes 12 byte-identical duplicates from 10,062 -> 10,050 unique images)
- Deterministic 70/15/15 random image split with seed 42 (no grouping)
- Supports both Stage 2 (Wagner 4-class severity grading) and Stage 1 (Binary screening)
"""

import argparse
import os
import hashlib
import glob
import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_md5(filepath: str, chunk_size: int = 65536) -> str:
    """Compute MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def audit_and_split_wagner_10k(
    data_dir: str = "wag5/data/wagner_10k",
    output_dir: str = "wag5/manifests",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Audit 10,062 Wagner images, remove 12 MD5 duplicates, and generate 70/15/15 random split.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Discover all JPG files in the 4 grade folders
    pattern = os.path.join(data_dir, "**", "*.jpg")
    filepaths = sorted(glob.glob(pattern, recursive=True))
    print(f"Total Wagner images discovered: {len(filepaths)}")

    records = []
    for fp in filepaths:
        norm_path = fp.replace("\\", "/")
        # Extract grade from path (e.g., 'Grade 1', 'Grade 2', etc.)
        parts = norm_path.split("/")
        grade_label = None
        for p in parts:
            if p.startswith("Grade "):
                grade_label = int(p.split(" ")[1])
                break

        if grade_label is None:
            continue

        md5_hash = compute_md5(fp)
        file_size = os.path.getsize(fp)
        filename = os.path.basename(fp)

        records.append({
            "path": norm_path,
            "filename": filename,
            "grade": grade_label,
            "file_size": file_size,
            "md5": md5_hash,
        })

    if not records:
        raise FileNotFoundError(f"No JPGs in Grade 1 through Grade 4 folders under {data_dir}")
    df = pd.DataFrame(records)
    print(f"Constructed manifest with {len(df)} entries.")
    print("Class distribution before deduplication:")
    print(df["grade"].value_counts().sort_index())

    # MD5 Deduplication
    initial_count = len(df)
    df_dedup = df.drop_duplicates(subset=["md5"], keep="first").copy().reset_index(drop=True)
    dedup_count = len(df_dedup)
    dups_removed = initial_count - dedup_count
    print(f"MD5 Deduplication: {initial_count} -> {dedup_count} ({dups_removed} duplicates removed)")
    if dups_removed != 12 or dedup_count != 10050:
        raise ValueError(
            f"Expected 12 exact duplicates and 10,050 unique images. "
            f"Found {dups_removed} duplicates and {dedup_count:,} unique images. "
            "Check the dataset version and folder layout."
        )

    # Sort deterministically by filename then MD5 before permuting with seed 42
    df_dedup = df_dedup.sort_values(by=["filename", "md5"]).reset_index(drop=True)

    # Deterministic 70/15/15 split using seed 42
    # n_test = floor(0.15 * N) = 1507
    # n_val = floor(0.15 * N) = 1507
    # n_train = N - n_val - n_test = 7036
    N = len(df_dedup)
    n_test = int(np.floor(0.15 * N))
    n_val = int(np.floor(0.15 * N))
    n_train = N - n_val - n_test

    np.random.seed(seed)
    perm = np.random.permutation(N)

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    df_dedup["split"] = ""
    df_dedup.loc[train_idx, "split"] = "train"
    df_dedup.loc[val_idx, "split"] = "val"
    df_dedup.loc[test_idx, "split"] = "test"

    # Print split stats
    print("\n--- Split Summary for Stage 2 (Wagner 4-Class) ---")
    print(df_dedup["split"].value_counts())
    print("\nTest Set Class Distribution:")
    test_dist = df_dedup[df_dedup["split"] == "test"]["grade"].value_counts().sort_index()
    print(test_dist)

    # A Roboflow prefix can link augmentations even when file hashes differ.
    source_ids = df_dedup["filename"].str.split(".rf.", regex=False).str[0]
    train_ids = set(source_ids[df_dedup["split"] == "train"])
    shared_test_images = int(source_ids[df_dedup["split"] == "test"].isin(train_ids).sum())
    print(f"Test images sharing a source ID with training: {shared_test_images}/{n_test}")

    # Save master manifest and per-split CSVs
    master_csv = os.path.join(output_dir, "stage2_wagner_manifest.csv")
    df_dedup.to_csv(master_csv, index=False)
    df_dedup[df_dedup["split"] == "train"].to_csv(os.path.join(output_dir, "stage2_train.csv"), index=False)
    df_dedup[df_dedup["split"] == "val"].to_csv(os.path.join(output_dir, "stage2_val.csv"), index=False)
    df_dedup[df_dedup["split"] == "test"].to_csv(os.path.join(output_dir, "stage2_test.csv"), index=False)
    print(f"Stage 2 manifests saved to {output_dir}")

    # Save audit report JSON
    audit_report = {
        "dataset": "Wagner 10k (khalidsiddiqui2003/dfu-dataset-annotated-into-4-classes)",
        "total_raw_images": initial_count,
        "exact_md5_duplicates_removed": dups_removed,
        "unique_images": dedup_count,
        "split_counts": {
            "train": int(n_train),
            "val": int(n_val),
            "test": int(n_test),
        },
        "test_distribution": {f"Grade_{k}": int(v) for k, v in test_dist.items()},
        "random_seed": seed,
        "test_images_with_training_source_id": shared_test_images,
        "group_aware": False,
    }
    with open(os.path.join(output_dir, "stage2_audit_report.json"), "w") as f:
        json.dump(audit_report, f, indent=2)

    return df_dedup


def audit_and_split_screening(
    data_dir: str = "wag5/data/screening",
    output_dir: str = "wag5/manifests",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Audit Stage 1 screening images (Abnormal vs Normal) and generate 70/15/15 random split.
    """
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(data_dir, "**", "*.jpg")
    filepaths = sorted(glob.glob(pattern, recursive=True))
    print(f"\nTotal Screening images discovered: {len(filepaths)}")

    records = []
    for fp in filepaths:
        norm_path = fp.replace("\\", "/")
        parts = norm_path.split("/")
        label = None
        for p in parts:
            if p.lower() in ["abnormal", "ulcer"]:
                label = 1  # Abnormal/Ulcer
                break
            elif p.lower() in ["normal", "healthy"]:
                label = 0  # Normal/Healthy skin
                break

        if label is None:
            continue

        md5_hash = compute_md5(fp)
        file_size = os.path.getsize(fp)
        filename = os.path.basename(fp)

        records.append({
            "path": norm_path,
            "filename": filename,
            "class_idx": label,
            "class_name": "abnormal" if label == 1 else "normal",
            "file_size": file_size,
            "md5": md5_hash,
        })

    if {r["class_idx"] for r in records} != {0, 1}:
        raise FileNotFoundError(f"Expected both Normal and Abnormal JPG folders under {data_dir}")
    df = pd.DataFrame(records)
    initial_count = len(df)
    df_dedup = df.drop_duplicates(subset=["md5"], keep="first").copy().reset_index(drop=True)
    dedup_count = len(df_dedup)
    dups_removed = initial_count - dedup_count
    print(f"Screening MD5 Deduplication: {initial_count} -> {dedup_count} ({dups_removed} duplicates removed)")

    df_dedup = df_dedup.sort_values(by=["filename", "md5"]).reset_index(drop=True)

    N = len(df_dedup)
    n_test = int(np.floor(0.15 * N))
    n_val = int(np.floor(0.15 * N))
    n_train = N - n_val - n_test

    np.random.seed(seed)
    perm = np.random.permutation(N)

    df_dedup["split"] = ""
    df_dedup.loc[perm[:n_train], "split"] = "train"
    df_dedup.loc[perm[n_train:n_train + n_val], "split"] = "val"
    df_dedup.loc[perm[n_train + n_val:], "split"] = "test"

    print("\n--- Split Summary for Stage 1 (Screening) ---")
    print(df_dedup["split"].value_counts())
    print("\nTest Set Class Distribution:")
    print(df_dedup[df_dedup["split"] == "test"]["class_name"].value_counts())

    df_dedup.to_csv(os.path.join(output_dir, "stage1_screening_manifest.csv"), index=False)
    df_dedup[df_dedup["split"] == "train"].to_csv(os.path.join(output_dir, "stage1_train.csv"), index=False)
    df_dedup[df_dedup["split"] == "val"].to_csv(os.path.join(output_dir, "stage1_val.csv"), index=False)
    df_dedup[df_dedup["split"] == "test"].to_csv(os.path.join(output_dir, "stage1_test.csv"), index=False)

    return df_dedup


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build random image splits with seed 42")
    parser.add_argument("--task", choices=["stage2_wagner", "stage1_screening", "both"],
                        default="stage2_wagner")
    args = parser.parse_args()
    if args.task in ("stage2_wagner", "both"):
        audit_and_split_wagner_10k()
    if args.task in ("stage1_screening", "both"):
        audit_and_split_screening()
