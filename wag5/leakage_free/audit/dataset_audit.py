"""
Phase 1: Full Dataset Audit for DFU Wagner Dataset B (Roboflow-augmented).
Produces a comprehensive per-image manifest with original group IDs,
MD5 hashes, and grouping confidence.
"""

import os
import hashlib
import csv
import re
from collections import Counter, defaultdict

# Point to the ACTUAL dataset inside wag5/data/ (not relative to leakage_free/)
_WAG5_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_ROOT = os.path.join(_WAG5_DIR, "data", "wagner_10k", "dfu")
AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(AUDIT_DIR, "audit_report.csv")
OUT_SUMMARY = os.path.join(AUDIT_DIR, "audit_summary.txt")


def md5_file(path, chunk_size=8192):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_original_id(filename):
    """
    Extract the original image ID from Roboflow-style filenames.
    Pattern: {original_id}.rf.{hash}.{ext}
    Examples:
        0cbt67mm0fr01_jpg.rf.171ec45b8ba024ba714dd8b9c62e71ab.jpg -> 0cbt67mm0fr01_jpg
        104_jpg.rf.086128a72c23068ca4657c37f4dddd93.jpg -> 104_jpg
        -_jpg.rf.abc123.jpg -> -_jpg
    Non-Roboflow files: just use filename stem.
    """
    parts = filename.split(".rf.")
    if len(parts) >= 2:
        original_id = parts[0]
        method = "roboflow_filename"
        confidence = "high"
    else:
        original_id = os.path.splitext(filename)[0]
        method = "filename_stem"
        confidence = "medium"
    return original_id, method, confidence


def main():
    print("=" * 70)
    print(" PHASE 1: DATASET AUDIT — DFU Wagner Dataset B")
    print("=" * 70)
    print(f"Dataset root: {DATASET_ROOT}")

    rows = []
    grade_map = {}  # filename -> grade
    split_map = {}  # filename -> original_split (from folder structure)

    # Walk through all splits and grade folders
    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.isdir(split_dir):
            continue
        for grade_dir in sorted(os.listdir(split_dir)):
            grade_path = os.path.join(split_dir, grade_dir)
            if not os.path.isdir(grade_path):
                continue
            # Extract grade number
            grade_match = re.search(r"(\d+)", grade_dir)
            grade_num = int(grade_match.group(1)) if grade_match else 0

            for fname in sorted(os.listdir(grade_path)):
                fpath = os.path.join(grade_path, fname)
                if not os.path.isfile(fpath):
                    continue

                original_id, method, confidence = extract_original_id(fname)
                file_size = os.path.getsize(fpath)
                file_hash = md5_file(fpath)

                # Relative path from wag5 root
                rel_path = os.path.relpath(fpath, _WAG5_DIR)
                rel_path = rel_path.replace("\\", "/")

                rows.append({
                    "path": rel_path,
                    "filename": fname,
                    "grade": grade_num,
                    "original_split": split,
                    "original_id": original_id,
                    "md5_hash": file_hash,
                    "file_size": file_size,
                    "grouping_method": method,
                    "confidence": confidence,
                })

    print(f"\nTotal image files scanned: {len(rows)}")

    if not rows:
        raise FileNotFoundError(f"No Wagner images found under {DATASET_ROOT}")

    # Compute group sizes
    group_counts = Counter(r["original_id"] for r in rows)
    for r in rows:
        r["group_size"] = group_counts[r["original_id"]]

    # Check for exact duplicates (same MD5)
    hash_counts = Counter(r["md5_hash"] for r in rows)
    exact_dup_hashes = {h for h, c in hash_counts.items() if c > 1}
    exact_dup_count = sum(c - 1 for h, c in hash_counts.items() if c > 1)

    # Check for cross-grade groups (same original_id in different grades)
    group_grades = defaultdict(set)
    for r in rows:
        group_grades[r["original_id"]].add(r["grade"])
    cross_grade_groups = {g for g, grades in group_grades.items() if len(grades) > 1}

    # Write CSV
    fieldnames = [
        "path", "filename", "grade", "original_split", "original_id",
        "group_size", "md5_hash", "file_size", "grouping_method", "confidence"
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Audit CSV saved: {OUT_CSV}")

    # Build summary
    total_files = len(rows)
    unique_groups = len(group_counts)
    unique_hashes = len(hash_counts)
    roboflow_files = sum(1 for r in rows if r["grouping_method"] == "roboflow_filename")
    non_roboflow = total_files - roboflow_files

    grade_dist_files = Counter(r["grade"] for r in rows)
    grade_dist_groups = Counter()
    for gid, grades in group_grades.items():
        for g in grades:
            grade_dist_groups[g] += 1

    # Group size distribution
    group_size_dist = Counter(group_counts.values())

    # Cross-split leakage in original dataset
    group_splits = defaultdict(set)
    for r in rows:
        group_splits[r["original_id"]].add(r["original_split"])
    leaked_groups = {g for g, s in group_splits.items() if len(s) > 1}

    summary_lines = [
        "=" * 70,
        " DATASET AUDIT SUMMARY — DFU Wagner Dataset B",
        "=" * 70,
        "",
        "1. FILE COUNTS",
        f"   Total image files:                {total_files}",
        f"   Unique MD5 hashes:                {unique_hashes}",
        f"   Exact duplicate files:            {exact_dup_count} (same MD5, different path)",
        f"   Files with Roboflow naming (.rf.): {roboflow_files}",
        f"   Files without .rf. naming:         {non_roboflow}",
        "",
        "2. ORIGINAL IMAGE GROUPS",
        f"   Unique original image IDs:        {unique_groups}",
        f"   Groups with cross-grade images:   {len(cross_grade_groups)}",
        "",
        "   Copies per original image:",
    ]
    for n_copies in sorted(group_size_dist.keys()):
        count = group_size_dist[n_copies]
        summary_lines.append(f"     {n_copies} copies: {count} originals")

    summary_lines += [
        "",
        "3. GRADE DISTRIBUTION",
        "   At file level:",
    ]
    for g in sorted(grade_dist_files.keys()):
        summary_lines.append(f"     Grade {g}: {grade_dist_files[g]} files")
    summary_lines.append("   At group level (unique originals):")
    for g in sorted(grade_dist_groups.keys()):
        summary_lines.append(f"     Grade {g}: {grade_dist_groups[g]} groups")

    summary_lines += [
        "",
        "4. CROSS-SPLIT LEAKAGE IN ORIGINAL DATASET",
        f"   Groups appearing in MULTIPLE splits: {len(leaked_groups)}",
    ]
    if leaked_groups:
        for gid in sorted(leaked_groups):
            splits = group_splits[gid]
            summary_lines.append(f"     {gid} -> {sorted(splits)}")

    summary_lines += [
        "",
        "5. CROSS-GRADE GROUPS (same original in different grades)",
        f"   Count: {len(cross_grade_groups)}",
    ]
    if cross_grade_groups:
        for gid in sorted(cross_grade_groups):
            grades = group_grades[gid]
            summary_lines.append(f"     {gid} -> Grades {sorted(grades)}")

    summary_lines += [
        "",
        "6. GROUPING METHODOLOGY",
        "   Roboflow filenames follow pattern: {original_id}.rf.{augmentation_hash}.{ext}",
        "   The part before '.rf.' identifies the original source image.",
        "   Multiple files sharing the same original_id are augmented copies of the",
        "   same wound photograph (rotated, flipped, color-shifted by Roboflow).",
        "   Grouping confidence: HIGH for .rf. files, MEDIUM for non-.rf. files.",
        "",
        "=" * 70,
    ]

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"\nSummary saved: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
