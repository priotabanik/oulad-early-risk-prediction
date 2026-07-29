"""
Advanced robustness and deployment analysis for the OULAD early-risk paper.

Run after placing this file beside oulad_complete_analysis.py:

    python code/oulad_robustness_analysis.py \
        --data-dir data \
        --output-dir outputs \
        --repeats 20 \
        --bootstrap-reps 1000

This script adds the analyses needed to strengthen the manuscript:
1. repeated presentation-level train/validation/test splits;
2. bootstrap confidence intervals on the primary held-out split;
3. paired model comparisons (gradient boosting versus logistic regression);
4. capacity-aware Top-k alert policies;
5. threshold-versus-intervention-burden analysis;
6. separate prediction of later withdrawal and failure.

Raw OULAD CSV files are never modified.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

# The script is designed to sit in the same folder as the primary pipeline.
from oulad_complete_analysis import (
    RANDOM_STATE,
    SplitData,
    build_checkpoint_dataset,
    calculate_metrics,
    get_feature_columns,
    make_group_splits,
    make_preprocessor,
    make_static_base,
    positive_probability,
    presentation_group_sets,
    read_required_files,
    split_from_group_sets,
    tune_threshold,
)

CHECKPOINT_DAY = 84
CAPACITY_LEVELS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
THRESHOLD_GRID = np.linspace(0.05, 0.80, 76)


def make_model(
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    preprocessor = make_preprocessor(numeric_features, categorical_features)

    if model_name == "Logistic regression":
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE,
        )
    elif model_name == "Gradient boosting":
        estimator = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )


def valid_binary_split(y: np.ndarray, split: SplitData) -> bool:
    return all(
        len(np.unique(y[idx])) == 2
        for idx in [split.train_idx, split.val_idx, split.test_idx]
    )


def random_presentation_split(
    data: pd.DataFrame,
    seed: int,
    max_attempts: int = 100,
) -> SplitData:
    """Create one random group-disjoint split without test-driven selection."""
    groups = data["presentation_group"].to_numpy()
    y = data["target_risk"].to_numpy()

    for attempt in range(max_attempts):
        current_seed = seed + attempt
        first = GroupShuffleSplit(
            n_splits=1,
            train_size=0.70,
            random_state=current_seed,
        )
        train_idx, temp_idx = next(first.split(data, y, groups))

        temp = data.iloc[temp_idx].reset_index()
        second = GroupShuffleSplit(
            n_splits=1,
            train_size=0.50,
            random_state=current_seed + 10000,
        )
        val_local, test_local = next(
            second.split(
                temp,
                temp["target_risk"].to_numpy(),
                temp["presentation_group"].to_numpy(),
            )
        )

        split = SplitData(
            train_idx=np.asarray(train_idx),
            val_idx=temp.iloc[val_local]["index"].to_numpy(),
            test_idx=temp.iloc[test_local]["index"].to_numpy(),
        )
        if valid_binary_split(y, split):
            return split

    raise RuntimeError("Could not construct a valid repeated presentation split.")


def fit_and_score(
    data: pd.DataFrame,
    split: SplitData,
    model_name: str,
    target_column: str = "target_risk",
) -> tuple[Pipeline, float, np.ndarray, np.ndarray, dict[str, float]]:
    numeric, categorical = get_feature_columns(data)
    features = numeric + categorical
    X = data[features]
    y = data[target_column].to_numpy()

    model = make_model(model_name, numeric, categorical)
    model.fit(X.iloc[split.train_idx], y[split.train_idx])

    val_prob = positive_probability(model, X.iloc[split.val_idx])
    threshold, validation_f2 = tune_threshold(y[split.val_idx], val_prob)

    test_prob = positive_probability(model, X.iloc[split.test_idx])
    test_y = y[split.test_idx]
    metrics = calculate_metrics(test_y, test_prob, threshold)
    metrics["validation_f2"] = validation_f2

    return model, threshold, test_y, test_prob, metrics


def repeated_split_stability(
    data: pd.DataFrame,
    repeats: int,
    results_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for repeat in range(repeats):
        split = random_presentation_split(data, seed=1000 + repeat * 37)
        for model_name in ["Logistic regression", "Gradient boosting"]:
            print(f"Repeated split {repeat + 1}/{repeats} | {model_name}")
            _, threshold, y_test, prob, metrics = fit_and_score(
                data, split, model_name
            )
            rows.append(
                {
                    "repeat": repeat + 1,
                    "model": model_name,
                    "test_n": len(y_test),
                    "test_prevalence": float(y_test.mean()),
                    "threshold": threshold,
                    **metrics,
                }
            )

    raw = pd.DataFrame(rows)
    raw.to_csv(results_dir / "repeated_split_metrics.csv", index=False)

    metric_names = [
        "recall",
        "precision",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier",
        "specificity",
    ]
    summary_rows = []
    for model_name, group in raw.groupby("model"):
        for metric in metric_names:
            values = group[metric].dropna().to_numpy()
            summary_rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "median": float(np.median(values)),
                    "ci_low": float(np.quantile(values, 0.025)),
                    "ci_high": float(np.quantile(values, 0.975)),
                    "repeats": len(values),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "repeated_split_summary.csv", index=False)

    # Separate plots avoid compressed multi-panel figures.
    for metric, label, filename in [
        ("roc_auc", "ROC-AUC", "split_stability_roc_auc.png"),
        ("pr_auc", "PR-AUC", "split_stability_pr_auc.png"),
        ("recall", "Recall", "split_stability_recall.png"),
    ]:
        grouped = [
            raw.loc[raw["model"] == name, metric].to_numpy()
            for name in ["Logistic regression", "Gradient boosting"]
        ]
        plt.figure(figsize=(7, 5))
        plt.boxplot(grouped, labels=["Logistic", "Gradient boosting"])
        plt.ylabel(label)
        plt.title(f"{label} across presentation-level splits")
        plt.ylim(0, 1.02)
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=220)
        plt.close()

    return raw


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metric_names = [
        "recall",
        "precision",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier",
        "specificity",
        "fpr",
        "fnr",
    ]
    values = {name: [] for name in metric_names}
    n = len(y_true)

    for _ in range(reps):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        pp = probability[idx]
        if len(np.unique(yt)) < 2:
            continue
        metrics = calculate_metrics(yt, pp, threshold)
        for name in metric_names:
            values[name].append(metrics[name])

    point = calculate_metrics(y_true, probability, threshold)
    rows = []
    for name in metric_names:
        arr = np.asarray(values[name], dtype=float)
        rows.append(
            {
                "metric": name,
                "estimate": point[name],
                "ci_low": np.quantile(arr, 0.025),
                "ci_high": np.quantile(arr, 0.975),
                "bootstrap_reps": len(arr),
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap_differences(
    y_true: np.ndarray,
    model_outputs: dict[str, tuple[np.ndarray, float]],
    reps: int,
    seed: int,
) -> pd.DataFrame:
    """Paired differences: Gradient boosting minus logistic regression."""
    gb_prob, gb_threshold = model_outputs["Gradient boosting"]
    lr_prob, lr_threshold = model_outputs["Logistic regression"]
    rng = np.random.default_rng(seed)
    n = len(y_true)
    metrics = ["recall", "precision", "f1", "roc_auc", "pr_auc", "brier"]
    differences = {metric: [] for metric in metrics}

    for _ in range(reps):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        gb = calculate_metrics(yt, gb_prob[idx], gb_threshold)
        lr = calculate_metrics(yt, lr_prob[idx], lr_threshold)
        for metric in metrics:
            differences[metric].append(gb[metric] - lr[metric])

    point_gb = calculate_metrics(y_true, gb_prob, gb_threshold)
    point_lr = calculate_metrics(y_true, lr_prob, lr_threshold)
    rows = []
    for metric in metrics:
        arr = np.asarray(differences[metric], dtype=float)
        rows.append(
            {
                "metric": metric,
                "difference_gb_minus_lr": point_gb[metric] - point_lr[metric],
                "ci_low": np.quantile(arr, 0.025),
                "ci_high": np.quantile(arr, 0.975),
                "bootstrap_reps": len(arr),
            }
        )
    return pd.DataFrame(rows)


def capacity_analysis(
    y_true: np.ndarray,
    probability: np.ndarray,
    results_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    rows = []
    n = len(y_true)
    order = np.argsort(-probability)

    for fraction in CAPACITY_LEVELS:
        k = max(1, math.ceil(fraction * n))
        pred = np.zeros(n, dtype=int)
        pred[order[:k]] = 1
        # A threshold just below the last selected probability reproduces top-k.
        selected_threshold = float(probability[order[k - 1]])
        metrics = calculate_metrics(y_true, probability, selected_threshold)
        # calculate_metrics may include ties beyond k; report exact top-k metrics too.
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        rows.append(
            {
                "capacity_fraction": fraction,
                "flagged_students": k,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
                "risk_cases_captured": tp,
                "risk_cases_missed": fn,
                "nonrisk_students_flagged": fp,
                "probability_cutoff": selected_threshold,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "capacity_policy_results.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.plot(out["capacity_fraction"] * 100, out["recall"] * 100, marker="o", label="Recall")
    plt.plot(out["capacity_fraction"] * 100, out["precision"] * 100, marker="o", label="Precision")
    plt.xlabel("Students flagged (%)")
    plt.ylabel("Performance (%)")
    plt.title("Capacity-aware alert policy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "capacity_precision_recall.png", dpi=220)
    plt.close()

    return out


def threshold_burden_analysis(
    y_true: np.ndarray,
    probability: np.ndarray,
    results_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLD_GRID:
        metrics = calculate_metrics(y_true, probability, float(threshold))
        rows.append(
            {
                "threshold": threshold,
                "alert_rate": (probability >= threshold).mean(),
                **metrics,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "threshold_burden_curve.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.plot(out["alert_rate"] * 100, out["recall"] * 100, label="Recall")
    plt.plot(out["alert_rate"] * 100, out["precision"] * 100, label="Precision")
    plt.xlabel("Students flagged (%)")
    plt.ylabel("Performance (%)")
    plt.title("Alert burden versus predictive performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "threshold_alert_burden.png", dpi=220)
    plt.close()
    return out


def outcome_specific_analysis(
    data: pd.DataFrame,
    fixed_group_sets: dict[str, set[str]],
    results_dir: Path,
) -> pd.DataFrame:
    rows = []
    task_definitions = {
        "Later withdrawal vs all other outcomes": {
            "filter": pd.Series(True, index=data.index),
            "target": data["final_result"].eq("Withdrawn").astype(int),
        },
        "Failure vs pass/distinction; withdrawals excluded": {
            "filter": data["final_result"].isin(["Fail", "Pass", "Distinction"]),
            "target": data["final_result"].eq("Fail").astype(int),
        },
    }

    for task_name, task in task_definitions.items():
        subset = data.loc[task["filter"]].copy().reset_index(drop=True)
        subset["target_task"] = task["target"].loc[task["filter"]].to_numpy()
        split = split_from_group_sets(subset, fixed_group_sets)
        y = subset["target_task"].to_numpy()
        if not valid_binary_split(y, split):
            print(f"Skipping task with an invalid class split: {task_name}")
            continue

        for model_name in ["Logistic regression", "Gradient boosting"]:
            _, threshold, y_test, prob, metrics = fit_and_score(
                subset,
                split,
                model_name,
                target_column="target_task",
            )
            rows.append(
                {
                    "task": task_name,
                    "model": model_name,
                    "test_n": len(y_test),
                    "test_prevalence": y_test.mean(),
                    "threshold": threshold,
                    **metrics,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "outcome_specific_results.csv", index=False)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.output_dir / "results"
    figures_dir = args.output_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Loading OULAD files...")
    frames = read_required_files(args.data_dir)
    base = make_static_base(frames)
    data = build_checkpoint_dataset(base, frames, CHECKPOINT_DAY)

    # Fixed primary split, consistent with the main pipeline.
    base_split = make_group_splits(base)
    fixed_group_sets = presentation_group_sets(base, base_split)
    fixed_split = split_from_group_sets(data, fixed_group_sets)

    numeric, categorical = get_feature_columns(data)
    features = numeric + categorical
    fixed_outputs: dict[str, tuple[np.ndarray, float]] = {}
    fixed_y: np.ndarray | None = None

    bootstrap_tables = []
    for model_name in ["Logistic regression", "Gradient boosting"]:
        print(f"Primary split robustness | {model_name}")
        _, threshold, y_test, prob, _ = fit_and_score(data, fixed_split, model_name)
        fixed_outputs[model_name] = (prob, threshold)
        fixed_y = y_test
        ci = bootstrap_metric_intervals(
            y_test,
            prob,
            threshold,
            reps=args.bootstrap_reps,
            seed=RANDOM_STATE + (0 if model_name.startswith("Logistic") else 1),
        )
        ci.insert(0, "model", model_name)
        bootstrap_tables.append(ci)

    assert fixed_y is not None
    bootstrap_df = pd.concat(bootstrap_tables, ignore_index=True)
    bootstrap_df.to_csv(results_dir / "primary_test_bootstrap_ci.csv", index=False)

    paired = paired_bootstrap_differences(
        fixed_y,
        fixed_outputs,
        reps=args.bootstrap_reps,
        seed=RANDOM_STATE + 50,
    )
    paired.to_csv(results_dir / "paired_model_differences.csv", index=False)

    gb_prob, _ = fixed_outputs["Gradient boosting"]
    capacity_analysis(fixed_y, gb_prob, results_dir, figures_dir)
    threshold_burden_analysis(fixed_y, gb_prob, results_dir, figures_dir)
    outcome_specific_analysis(data, fixed_group_sets, results_dir)

    repeated_split_stability(
        data,
        repeats=args.repeats,
        results_dir=results_dir,
        figures_dir=figures_dir,
    )

    summary_lines = [
        "ADVANCED ROBUSTNESS ANALYSIS COMPLETE",
        "=" * 50,
        f"Checkpoint: day {CHECKPOINT_DAY}",
        f"Repeated presentation splits: {args.repeats}",
        f"Bootstrap repetitions: {args.bootstrap_reps}",
        "",
        "Generated files:",
        "- repeated_split_metrics.csv",
        "- repeated_split_summary.csv",
        "- primary_test_bootstrap_ci.csv",
        "- paired_model_differences.csv",
        "- capacity_policy_results.csv",
        "- threshold_burden_curve.csv",
        "- outcome_specific_results.csv",
    ]
    (results_dir / "robustness_run_summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    print("Advanced robustness analysis complete.")


if __name__ == "__main__":
    main()
