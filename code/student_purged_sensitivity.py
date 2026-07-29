"""
Student-purged sensitivity analysis for the fixed presentation split.

Purpose:
- Keep the original presentation-held-out split.
- Remove validation/test rows whose student IDs were already seen in training.
- Refit and evaluate logistic regression and gradient boosting at day 84.
- Compare purged results with the original fixed-split results.

Run from the project root:

    python code/student_purged_sensitivity.py --data-dir data --output-dir outputs

Outputs:
    outputs/results/student_purged_sensitivity.csv
    outputs/results/student_purged_cohort_audit.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oulad_complete_analysis import (
    build_checkpoint_dataset,
    calculate_metrics,
    get_feature_columns,
    make_group_splits,
    make_models,
    make_static_base,
    positive_probability,
    read_required_files,
    tune_threshold,
)

CHECKPOINT_DAY = 84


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
    data = build_checkpoint_dataset(base, frames, CHECKPOINT_DAY)

    # Reconstruct the exact presentation assignments used by the primary run.
    # The checkpoint dataset may contain fewer rows than the full base table,
    # so base-table positional indices cannot safely be reused with .iloc.
    split_audit_path = results_dir / "split_audit.csv"

    if split_audit_path.exists():
        split_audit = pd.read_csv(split_audit_path)

        def presentation_set(split_name: str) -> set[str]:
            value = split_audit.loc[
                split_audit["split"].eq(split_name),
                "presentation_names",
            ].iloc[0]
            return {
                item.strip()
                for item in str(value).split("|")
                if item.strip()
            }

        train_presentations = presentation_set("train")
        validation_presentations = presentation_set("validation")
        test_presentations = presentation_set("test")

        assert train_presentations.isdisjoint(validation_presentations)
        assert train_presentations.isdisjoint(test_presentations)
        assert validation_presentations.isdisjoint(test_presentations)

        train = data.loc[
            data["presentation_group"].isin(train_presentations)
        ].copy()
        validation = data.loc[
            data["presentation_group"].isin(validation_presentations)
        ].copy()
        test = data.loc[
            data["presentation_group"].isin(test_presentations)
        ].copy()
    else:
        # Fallback for projects without a saved split audit.
        split = make_group_splits(data)
        train = data.iloc[split.train_idx].copy()
        validation = data.iloc[split.val_idx].copy()
        test = data.iloc[split.test_idx].copy()

    train_ids = set(train["id_student"].dropna().astype(int))

    validation_keep = ~validation["id_student"].astype(int).isin(train_ids)
    test_keep = ~test["id_student"].astype(int).isin(train_ids)

    validation_purged = validation.loc[validation_keep].copy().reset_index(drop=True)
    test_purged = test.loc[test_keep].copy().reset_index(drop=True)

    cohort_audit = pd.DataFrame(
        [
            {
                "split": "train",
                "rows_before": len(train),
                "rows_after": len(train),
                "rows_removed": 0,
                "percent_removed": 0.0,
            },
            {
                "split": "validation",
                "rows_before": len(validation),
                "rows_after": len(validation_purged),
                "rows_removed": len(validation) - len(validation_purged),
                "percent_removed": (
                    100 * (len(validation) - len(validation_purged)) / len(validation)
                    if len(validation)
                    else 0.0
                ),
            },
            {
                "split": "test",
                "rows_before": len(test),
                "rows_after": len(test_purged),
                "rows_removed": len(test) - len(test_purged),
                "percent_removed": (
                    100 * (len(test) - len(test_purged)) / len(test)
                    if len(test)
                    else 0.0
                ),
            },
        ]
    )

    numeric, categorical = get_feature_columns(data)
    features = numeric + categorical

    assert "id_student" not in features
    assert not any(str(c).startswith("target_") for c in features)

    X_train = train[features]
    y_train = train["target_risk"].to_numpy()

    X_val = validation_purged[features]
    y_val = validation_purged["target_risk"].to_numpy()

    X_test = test_purged[features]
    y_test = test_purged["target_risk"].to_numpy()

    models = make_models(numeric, categorical)

    rows = []
    for model_name in ["Logistic regression", "Gradient boosting"]:
        print(f"Fitting {model_name} on purged evaluation cohorts...")
        model = models[model_name]
        model.fit(X_train, y_train)

        val_prob = positive_probability(model, X_val)
        threshold, validation_f2 = tune_threshold(y_val, val_prob)

        test_prob = positive_probability(model, X_test)
        metrics = calculate_metrics(y_test, test_prob, threshold)

        rows.append(
            {
                "checkpoint_day": CHECKPOINT_DAY,
                "model": model_name,
                "validation_n_purged": len(y_val),
                "test_n_purged": len(y_test),
                "test_risk_prevalence": float(y_test.mean()),
                "validation_f2": validation_f2,
                **metrics,
            }
        )

    results = pd.DataFrame(rows)

    cohort_path = results_dir / "student_purged_cohort_audit.csv"
    results_path = results_dir / "student_purged_sensitivity.csv"

    cohort_audit.to_csv(cohort_path, index=False)
    results.to_csv(results_path, index=False)

    print("\nStudent-purged sensitivity analysis complete.\n")
    print(cohort_audit.to_string(index=False))
    print()
    print(results.to_string(index=False))
    print(f"\nSaved: {cohort_path}")
    print(f"Saved: {results_path}")


if __name__ == "__main__":
    main()
