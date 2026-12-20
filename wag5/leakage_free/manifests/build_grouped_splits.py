"""
Phase 2: Build Leakage-Resistant Group-Based Splits for DFU Wagner Dataset B.

Rules:
1. ALL augmented copies of the same original wound go to the SAME split.
2. Stratified by majority grade at the group level.
3. Use majority grade solely for stratification and keep individual image labels.
4. 70% train / 15% val / 15% test at the GROUP level.
5. Seed = 42 for reproducibility.
6. Output: manifest CSV compatible with existing dataset.py
"""

import os
import csv
import random
from collections import Counter, defaultdict

_WAG5_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audit", "audit_report.csv")
MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
OUT_MANIFEST = os.path.join(MANIFEST_DIR, "stage2_grouped_manifest.csv")
VERIFICATION_FILE = os.path.join(MANIFEST_DIR, "leakage_verification.txt")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def main():
    print("=" * 70)
    print(" PHASE 2: GROUP-BASED LEAKAGE-RESISTANT SPLITTING")
    print("=" * 70)

    # 1. Load audit report
    audit_rows = []
    with open(AUDIT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["grade"] = int(row["grade"])
            row["group_size"] = int(row["group_size"])
            audit_rows.append(row)
    print(f"Loaded {len(audit_rows)} images from audit report")

    if not audit_rows:
        raise ValueError("Empty audit report. Check the dataset and rerun dataset_audit.py.")

    # 2. Build groups: original_id -> list of image rows
    groups = defaultdict(list)
    for row in audit_rows:
        groups[row["original_id"]].append(row)
    print(f"Unique original groups: {len(groups)}")

    # 3. Assign majority grade to each group
    group_info = {}  # original_id -> {"grade": majority_grade, "images": [...]}
    for gid, images in groups.items():
        grade_counts = Counter(img["grade"] for img in images)
        # Majority vote; ties go to higher grade for stratification
        majority_grade = max(grade_counts.keys(), key=lambda g: (grade_counts[g], g))
        group_info[gid] = {
            "grade": majority_grade,
            "images": images,
            "size": len(images),
            "is_cross_grade": len(grade_counts) > 1,
        }

    # Count cross-grade groups
    cross_grade = sum(1 for g in group_info.values() if g["is_cross_grade"])
    print(f"Cross-grade groups (noisy labels): {cross_grade}")

    # 4. Stratified group-level split
    #    Group groups by their majority grade, then split each grade independently
    grade_groups = defaultdict(list)  # grade -> [original_id, ...]
    for gid, info in group_info.items():
        grade_groups[info["grade"]].append(gid)

    random.seed(SEED)

    split_assignment = {}  # original_id -> "train" / "val" / "test"
    split_stats = {"train": Counter(), "val": Counter(), "test": Counter()}

    for grade in sorted(grade_groups.keys()):
        gids = sorted(grade_groups[grade])  # Sort for reproducibility
        random.shuffle(gids)

        n_total = len(gids)
        n_test = max(1, round(n_total * TEST_RATIO))
        n_val = max(1, round(n_total * VAL_RATIO))
        n_train = n_total - n_test - n_val

        for i, gid in enumerate(gids):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            split_assignment[gid] = split
            split_stats[split][grade] += 1

    # 5. Build manifest CSV
    manifest_rows = []
    for gid, info in group_info.items():
        split = split_assignment[gid]
        for img in info["images"]:
            # Use wag5-relative path for compatibility with existing dataset.py
            manifest_rows.append({
                "path": "wag5/" + img["path"] if not img["path"].startswith("wag5/") else img["path"],
                "filename": img["filename"],
                "grade": img["grade"],
                "original_id": gid,
                "md5": img["md5_hash"],
                "split": split,
            })

    # Sort for reproducibility
    manifest_rows.sort(key=lambda r: r["path"])

    with open(OUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "filename", "grade", "original_id", "md5", "split"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nManifest saved: {OUT_MANIFEST}")

    # 6. Print split statistics
    total_groups = len(group_info)
    total_images = len(manifest_rows)

    print(f"\n{'='*70}")
    print(f" SPLIT STATISTICS")
    print(f"{'='*70}")

    for split in ["train", "val", "test"]:
        n_groups = sum(split_stats[split].values())
        n_images = sum(1 for r in manifest_rows if r["split"] == split)
        pct_groups = n_groups / total_groups * 100
        pct_images = n_images / total_images * 100
        print(f"\n  {split.upper()}: {n_groups} groups ({pct_groups:.1f}%) / {n_images} images ({pct_images:.1f}%)")
        for grade in sorted(split_stats[split].keys()):
            g_imgs = sum(1 for r in manifest_rows if r["split"] == split and r["grade"] == grade)
            print(f"    Grade {grade}: {split_stats[split][grade]} groups / {g_imgs} images")

    # 7. LEAKAGE VERIFICATION
    print(f"\n{'='*70}")
    print(f" LEAKAGE VERIFICATION")
    print(f"{'='*70}")

    # Check 1: No original_id in multiple splits
    gid_splits = defaultdict(set)
    for r in manifest_rows:
        gid_splits[r["original_id"]].add(r["split"])
    leaked_groups = {g: s for g, s in gid_splits.items() if len(s) > 1}

    # Check 2: No MD5 in multiple splits
    hash_splits = defaultdict(set)
    for r in manifest_rows:
        hash_splits[r["md5"]].add(r["split"])
    leaked_hashes = {h: s for h, s in hash_splits.items() if len(s) > 1}

    verification_lines = [
        "=" * 70,
        " LEAKAGE VERIFICATION REPORT",
        "=" * 70,
        "",
        f"Total images: {total_images}",
        f"Total original groups: {total_groups}",
        "",
        "CHECK 1: No original_id crosses splits",
        f"  Groups in multiple splits: {len(leaked_groups)}",
    ]
    if leaked_groups:
        for g, s in sorted(leaked_groups.items()):
            verification_lines.append(f"    LEAK: {g} -> {sorted(s)}")
        verification_lines.append("  RESULT: FAILED")
    else:
        verification_lines.append("  RESULT: PASSED (zero leakage)")

    verification_lines += [
        "",
        "CHECK 2: No MD5 hash crosses splits",
        f"  Hashes in multiple splits: {len(leaked_hashes)}",
    ]
    if leaked_hashes:
        for h, s in sorted(leaked_hashes.items()):
            verification_lines.append(f"    LEAK: {h} -> {sorted(s)}")
        verification_lines.append("  RESULT: FAILED")
    else:
        verification_lines.append("  RESULT: PASSED (zero leakage)")

    verification_lines += [
        "",
        "OVERALL: " + ("ALL CHECKS PASSED" if not leaked_groups and not leaked_hashes else "LEAKAGE DETECTED"),
        "",
        "=" * 70,
    ]

    verification_text = "\n".join(verification_lines)
    print(verification_text)

    with open(VERIFICATION_FILE, "w", encoding="utf-8") as f:
        f.write(verification_text)
    if leaked_groups or leaked_hashes:
        raise ValueError("Split overlap detected. Check leakage_verification.txt before training.")
    print(f"Verification report saved: {VERIFICATION_FILE}")


if __name__ == "__main__":
    main()
