"""
Audit student-ID overlap across the fixed train/validation/test presentation split.

Run from the project root:

    python code/student_overlap_audit.py --data-dir data --output-dir outputs

Output:
    outputs/results/student_overlap_audit.csv
    outputs/results/student_overlap_ids.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from oulad_complete_analysis import (
    make_group_splits,
    make_static_base,
    read_required_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder containing the seven OULAD CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Project output folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    frames = read_required_files(args.data_dir)
    base = make_static_base(frames)
    split = make_group_splits(base)

    train = base.iloc[split.train_idx].copy()
    validation = base.iloc[split.val_idx].copy()
    test = base.iloc[split.test_idx].copy()

    train_ids = set(train["id_student"].dropna().astype(int))
    validation_ids = set(validation["id_student"].dropna().astype(int))
    test_ids = set(test["id_student"].dropna().astype(int))

    train_validation = train_ids & validation_ids
    train_test = train_ids & test_ids
    validation_test = validation_ids & test_ids
    all_three = train_ids & validation_ids & test_ids

    test_seen_before = test_ids & (train_ids | validation_ids)
    test_rows_seen_before = test["id_student"].astype(int).isin(
        train_ids | validation_ids
    )

    summary = pd.DataFrame(
        [
            {
                "measure": "train_rows",
                "value": len(train),
                "denominator": len(base),
                "percent": 100 * len(train) / len(base),
            },
            {
                "measure": "validation_rows",
                "value": len(validation),
                "denominator": len(base),
                "percent": 100 * len(validation) / len(base),
            },
            {
                "measure": "test_rows",
                "value": len(test),
                "denominator": len(base),
                "percent": 100 * len(test) / len(base),
            },
            {
                "measure": "unique_train_students",
                "value": len(train_ids),
                "denominator": len(train_ids),
                "percent": 100.0,
            },
            {
                "measure": "unique_validation_students",
                "value": len(validation_ids),
                "denominator": len(validation_ids),
                "percent": 100.0,
            },
            {
                "measure": "unique_test_students",
                "value": len(test_ids),
                "denominator": len(test_ids),
                "percent": 100.0,
            },
            {
                "measure": "train_validation_overlap_students",
                "value": len(train_validation),
                "denominator": len(validation_ids),
                "percent": (
                    100 * len(train_validation) / len(validation_ids)
                    if validation_ids
                    else 0.0
                ),
            },
            {
                "measure": "train_test_overlap_students",
                "value": len(train_test),
                "denominator": len(test_ids),
                "percent": (
                    100 * len(train_test) / len(test_ids)
                    if test_ids
                    else 0.0
                ),
            },
            {
                "measure": "validation_test_overlap_students",
                "value": len(validation_test),
                "denominator": len(test_ids),
                "percent": (
                    100 * len(validation_test) / len(test_ids)
                    if test_ids
                    else 0.0
                ),
            },
            {
                "measure": "students_present_in_all_three_splits",
                "value": len(all_three),
                "denominator": len(test_ids),
                "percent": (
                    100 * len(all_three) / len(test_ids)
                    if test_ids
                    else 0.0
                ),
            },
            {
                "measure": "test_students_seen_in_train_or_validation",
                "value": len(test_seen_before),
                "denominator": len(test_ids),
                "percent": (
                    100 * len(test_seen_before) / len(test_ids)
                    if test_ids
                    else 0.0
                ),
            },
            {
                "measure": "test_rows_from_seen_students",
                "value": int(test_rows_seen_before.sum()),
                "denominator": len(test),
                "percent": (
                    100 * test_rows_seen_before.mean()
                    if len(test)
                    else 0.0
                ),
            },
        ]
    )

    overlap_ids = pd.DataFrame(
        {
            "id_student": sorted(train_ids | validation_ids | test_ids)
        }
    )
    overlap_ids["in_train"] = overlap_ids["id_student"].isin(train_ids)
    overlap_ids["in_validation"] = overlap_ids["id_student"].isin(validation_ids)
    overlap_ids["in_test"] = overlap_ids["id_student"].isin(test_ids)

    summary.to_csv(
        results_dir / "student_overlap_audit.csv",
        index=False,
    )
    overlap_ids.to_csv(
        results_dir / "student_overlap_ids.csv",
        index=False,
    )

    print("\nStudent-overlap audit complete.\n")
    print(summary.to_string(index=False))
    print(
        f"\nSaved: {results_dir / 'student_overlap_audit.csv'}"
    )
    print(
        f"Saved: {results_dir / 'student_overlap_ids.csv'}"
    )


if __name__ == "__main__":
    main()
