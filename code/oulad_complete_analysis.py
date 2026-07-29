"""
Complete OULAD early-risk prediction pipeline.

Paper:
"Interpretable and Fair Early Prediction of Student Academic Risk
 in Online Learning Environments"

Expected raw files in DATA_DIR:
    assessments.csv
    courses.csv
    studentAssessment.csv
    studentInfo.csv
    studentRegistration.csv
    studentVle.csv
    vle.csv

Outputs:
    results/data_audit.csv
    results/class_distribution.csv
    results/model_metrics_all_weeks.csv
    results/ablation_results.csv
    results/subgroup_metrics.csv
    results/feature_importance.csv
    results/sensitivity_fail_only.csv
    figures/early_prediction_recall.png
    figures/early_prediction_auc.png
    figures/calibration_best_model.png
    figures/top_feature_importance.png
    results/run_summary.txt

Run:
    python oulad_complete_analysis.py --data-dir "C:/path/to/OULAD"

Notes:
- The primary label is Fail or Withdrawn versus Pass or Distinction.
- Features use only information available on or before each checkpoint day.
- Course-presentation groups are separated across training, validation, and test.
- Thresholds are tuned on validation data only.
- The script reports error disparities; it does not claim that a model is
  substantively "fair" from metrics alone.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
CHECKPOINT_DAYS = [14, 28, 56, 84]
PRIMARY_THRESHOLD_OBJECTIVE_BETA = 2.0
MIN_GROUP_TOTAL = 100
MIN_GROUP_POSITIVES = 30
BOOTSTRAP_REPS = 500


@dataclass
class SplitData:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def read_required_files(data_dir: Path) -> dict[str, pd.DataFrame]:
    required = {
        "assessments": "assessments.csv",
        "courses": "courses.csv",
        "studentAssessment": "studentAssessment.csv",
        "studentInfo": "studentInfo.csv",
        "studentRegistration": "studentRegistration.csv",
        "studentVle": "studentVle.csv",
        "vle": "vle.csv",
    }

    missing = [name for name in required.values() if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing OULAD files:\n- " + "\n- ".join(missing)
            + f"\n\nChecked folder: {data_dir.resolve()}"
        )

    frames: dict[str, pd.DataFrame] = {}
    for key, filename in required.items():
        path = data_dir / filename
        # Treat the question-mark marker used in some OULAD mirrors as missing.
        frames[key] = pd.read_csv(path, na_values=["?"])
        print(f"Loaded {filename:<28} {frames[key].shape}")
    return frames


def save_data_audit(frames: dict[str, pd.DataFrame], results_dir: Path) -> None:
    rows = []
    for name, df in frames.items():
        rows.append(
            {
                "table": name,
                "rows": len(df),
                "columns": df.shape[1],
                "duplicate_rows": int(df.duplicated().sum()),
                "missing_cells": int(df.isna().sum().sum()),
                "missing_cell_percent": round(
                    100 * df.isna().sum().sum() / max(df.size, 1), 4
                ),
            }
        )
    pd.DataFrame(rows).to_csv(results_dir / "data_audit.csv", index=False)

    info = frames["studentInfo"]
    class_dist = (
        info["final_result"]
        .value_counts(dropna=False)
        .rename_axis("final_result")
        .reset_index(name="count")
    )
    class_dist["percent"] = 100 * class_dist["count"] / class_dist["count"].sum()
    class_dist.to_csv(results_dir / "class_distribution.csv", index=False)


def validate_outcomes(student_info: pd.DataFrame) -> None:
    expected = {"Pass", "Distinction", "Fail", "Withdrawn"}
    observed = set(student_info["final_result"].dropna().astype(str).unique())
    unexpected = observed - expected
    missing_expected = expected - observed
    if unexpected:
        raise ValueError(f"Unexpected final_result values: {sorted(unexpected)}")
    if missing_expected:
        warnings.warn(f"Expected result categories not found: {sorted(missing_expected)}")


def make_static_base(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    info = frames["studentInfo"].copy()
    reg = frames["studentRegistration"].copy()
    courses = frames["courses"].copy()

    validate_outcomes(info)

    keys = ["code_module", "code_presentation", "id_student"]

    # Keep registration date as an available-at-start feature.
    # date_unregistration is retained only to define who is still at risk at
    # each prediction checkpoint; it is excluded from model features.
    reg_small = reg[keys + ["date_registration", "date_unregistration"]].copy()

    base = info.merge(reg_small, on=keys, how="left", validate="one_to_one")
    base = base.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )

    base["target_risk"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    base["target_fail_only"] = (base["final_result"] == "Fail").astype(int)
    base["presentation_group"] = (
        base["code_module"].astype(str) + "_" + base["code_presentation"].astype(str)
    )

    # Remove exact duplicate student-course-presentation rows if any.
    base = base.drop_duplicates(subset=keys).reset_index(drop=True)
    return base


def build_vle_features(
    student_vle: pd.DataFrame,
    vle: pd.DataFrame,
    checkpoint_day: int,
) -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]

    x = student_vle.loc[student_vle["date"] <= checkpoint_day].copy()

    if x.empty:
        return pd.DataFrame(columns=keys)

    x = x.merge(
        vle[["code_module", "code_presentation", "id_site", "activity_type"]],
        on=["code_module", "code_presentation", "id_site"],
        how="left",
        validate="many_to_one",
    )

    summary = (
        x.groupby(keys, as_index=False)
        .agg(
            vle_clicks=("sum_click", "sum"),
            vle_active_days=("date", "nunique"),
            vle_resources=("id_site", "nunique"),
            vle_activity_types=("activity_type", "nunique"),
            vle_last_active_day=("date", "max"),
            vle_mean_clicks_active_day=("sum_click", "mean"),
        )
    )

    # Activity-type click totals add interpretable behavioral detail.
    activity = (
        x.pivot_table(
            index=keys,
            columns="activity_type",
            values="sum_click",
            aggfunc="sum",
            fill_value=0,
        )
        .add_prefix("clicks_type_")
        .reset_index()
    )

    return summary.merge(activity, on=keys, how="left")


def build_assessment_features(
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    checkpoint_day: int,
) -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]

    a = assessments.copy()
    sa = student_assessment.copy()

    # UCI's CSV copy may store missing assessment dates as "?".
    # Convert all fields used in numeric comparisons/calculations explicitly.
    for column in ["date", "weight"]:
        if column in a.columns:
            a[column] = pd.to_numeric(a[column], errors="coerce")

    for column in ["date_submitted", "score"]:
        if column in sa.columns:
            sa[column] = pd.to_numeric(sa[column], errors="coerce")

    merged = sa.merge(
        a[
            [
                "code_module",
                "code_presentation",
                "id_assessment",
                "assessment_type",
                "date",
                "weight",
            ]
        ],
        on="id_assessment",
        how="left",
        validate="many_to_one",
        suffixes=("", "_assessment"),
    )

    # Keep only work actually submitted by the checkpoint.
    # Also require that the scheduled assessment date is not after checkpoint
    # where date metadata are available.
    eligible = merged["date_submitted"].le(checkpoint_day)
    eligible &= merged["date"].isna() | merged["date"].le(checkpoint_day)
    x = merged.loc[eligible].copy()

    if x.empty:
        return pd.DataFrame(columns=keys)

    x["weighted_score_contribution"] = x["score"] * x["weight"].fillna(0) / 100.0
    x["is_late"] = x["date"].notna() & x["date_submitted"].gt(x["date"])

    summary = (
        x.groupby(keys, as_index=False)
        .agg(
            assessment_submissions=("id_assessment", "nunique"),
            assessment_mean_score=("score", "mean"),
            assessment_min_score=("score", "min"),
            assessment_max_score=("score", "max"),
            assessment_score_sd=("score", "std"),
            assessment_weight_completed=("weight", "sum"),
            assessment_weighted_score=("weighted_score_contribution", "sum"),
            assessment_late_submissions=("is_late", "sum"),
            assessment_last_submission_day=("date_submitted", "max"),
        )
    )

    by_type = (
        x.pivot_table(
            index=keys,
            columns="assessment_type",
            values="score",
            aggfunc="mean",
        )
        .add_prefix("mean_score_type_")
        .reset_index()
    )

    return summary.merge(by_type, on=keys, how="left")


def build_checkpoint_dataset(
    base: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    checkpoint_day: int,
) -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]

    vle_features = build_vle_features(
        frames["studentVle"], frames["vle"], checkpoint_day
    )
    assessment_features = build_assessment_features(
        frames["studentAssessment"], frames["assessments"], checkpoint_day
    )

    # Landmark cohort: include only students who are still registered at the
    # checkpoint. Students who already withdrew cannot be "predicted early"
    # because their outcome is already known.
    eligible_base = base.loc[
        base["date_unregistration"].isna()
        | base["date_unregistration"].gt(checkpoint_day)
    ].copy()

    out = eligible_base.merge(vle_features, on=keys, how="left")
    out = out.merge(assessment_features, on=keys, how="left")

    # Behavioral/assessment absence before the checkpoint means zero activity,
    # not a missing demographic value.
    generated_prefixes = (
        "vle_",
        "clicks_type_",
        "assessment_",
        "mean_score_type_",
    )
    generated_cols = [
        c for c in out.columns if c.startswith(generated_prefixes)
    ]
    out[generated_cols] = out[generated_cols].fillna(0)

    out["checkpoint_day"] = checkpoint_day
    return out.reset_index(drop=True)


def make_group_splits(base: pd.DataFrame) -> SplitData:
    groups = base["presentation_group"].to_numpy()
    y = base["target_risk"].to_numpy()

    # 70% train, 30% temporary by whole course presentations.
    first = GroupShuffleSplit(
        n_splits=100,
        train_size=0.70,
        random_state=RANDOM_STATE,
    )

    best_first = None
    best_score = math.inf
    overall_rate = y.mean()

    # Select a group split whose class prevalence is reasonably balanced.
    for train_idx, temp_idx in first.split(base, y, groups):
        score = abs(y[train_idx].mean() - overall_rate) + abs(
            y[temp_idx].mean() - overall_rate
        )
        if score < best_score:
            best_score = score
            best_first = (train_idx, temp_idx)

    assert best_first is not None
    train_idx, temp_idx = best_first

    temp = base.iloc[temp_idx].reset_index()
    temp_groups = temp["presentation_group"].to_numpy()
    temp_y = temp["target_risk"].to_numpy()

    second = GroupShuffleSplit(
        n_splits=100,
        train_size=0.50,
        random_state=RANDOM_STATE + 1,
    )

    best_second = None
    best_score = math.inf
    temp_rate = temp_y.mean()

    for val_local, test_local in second.split(temp, temp_y, temp_groups):
        score = abs(temp_y[val_local].mean() - temp_rate) + abs(
            temp_y[test_local].mean() - temp_rate
        )
        if score < best_score:
            best_score = score
            best_second = (val_local, test_local)

    assert best_second is not None
    val_local, test_local = best_second

    val_idx = temp.iloc[val_local]["index"].to_numpy()
    test_idx = temp.iloc[test_local]["index"].to_numpy()

    return SplitData(
        train_idx=np.asarray(train_idx),
        val_idx=np.asarray(val_idx),
        test_idx=np.asarray(test_idx),
    )


def presentation_group_sets(
    base: pd.DataFrame,
    split: SplitData,
) -> dict[str, set[str]]:
    """Store fixed presentation assignments for reuse at every checkpoint."""
    return {
        "train": set(base.iloc[split.train_idx]["presentation_group"]),
        "validation": set(base.iloc[split.val_idx]["presentation_group"]),
        "test": set(base.iloc[split.test_idx]["presentation_group"]),
    }


def split_from_group_sets(
    data: pd.DataFrame,
    group_sets: dict[str, set[str]],
) -> SplitData:
    """Create positional indices for a checkpoint-specific landmark cohort."""
    groups = data["presentation_group"]
    train_idx = np.flatnonzero(groups.isin(group_sets["train"]).to_numpy())
    val_idx = np.flatnonzero(groups.isin(group_sets["validation"]).to_numpy())
    test_idx = np.flatnonzero(groups.isin(group_sets["test"]).to_numpy())

    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("A checkpoint split is empty after landmark filtering.")

    return SplitData(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def safe_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def get_feature_columns(
    df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    excluded = {
        "target_risk",
        "target_fail_only",
        "final_result",
        "id_student",
        "presentation_group",
        "checkpoint_day",
        "date_unregistration",
    }

    candidate = [
        column
        for column in df.columns
        if column not in excluded
        and not str(column).startswith("target_")
    ]

    categorical = [
        column
        for column in candidate
        if df[column].dtype == "object"
        or str(df[column].dtype).startswith("category")
    ]

    numeric = [
        column
        for column in candidate
        if column not in categorical
    ]

    all_features = numeric + categorical

    assert not any(
        str(column).startswith("target_")
        for column in all_features
    ), "Target leakage detected: a target column entered the feature set."

    assert "final_result" not in all_features, (
        "Target leakage detected: final_result entered the feature set."
    )

    assert "date_unregistration" not in all_features, (
        "Target leakage detected: date_unregistration entered the feature set."
    )

    return numeric, categorical


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", safe_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def make_models(
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Pipeline]:
    preprocessor = make_preprocessor(numeric_features, categorical_features)

    estimators = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        "Decision tree": DecisionTreeClassifier(
            max_depth=7,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                ("model", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return 1 / (1 + np.exp(-scores))


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    beta: float = PRIMARY_THRESHOLD_OBJECTIVE_BETA,
) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_score = -np.inf

    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, float(best_score)


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    fnr = fn / (fn + tp) if (fn + tp) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan

    roc_auc = (
        roc_auc_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2
        else np.nan
    )
    pr_auc = (
        average_precision_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier_score_loss(y_true, probabilities),
        "specificity": specificity,
        "fnr": fnr,
        "fpr": fpr,
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_evaluate_all(
    checkpoint_data: dict[int, pd.DataFrame],
    checkpoint_splits: dict[int, SplitData],
    results_dir: Path,
) -> tuple[pd.DataFrame, dict[tuple[int, str], Pipeline]]:
    rows: list[dict[str, Any]] = []
    fitted: dict[tuple[int, str], Pipeline] = {}

    for day, data in checkpoint_data.items():
        split = checkpoint_splits[day]
        numeric, categorical = get_feature_columns(data)
        feature_cols = numeric + categorical

        X = data[feature_cols]
        y = data["target_risk"].to_numpy()

        X_train = X.iloc[split.train_idx]
        y_train = y[split.train_idx]
        X_val = X.iloc[split.val_idx]
        y_val = y[split.val_idx]
        X_test = X.iloc[split.test_idx]
        y_test = y[split.test_idx]

        models = make_models(numeric, categorical)

        for model_name, model in models.items():
            print(f"Day {day:>3} | {model_name}")
            model.fit(X_train, y_train)

            val_prob = positive_probability(model, X_val)

            if model_name == "Majority baseline":
                threshold = 0.5
                validation_f2 = fbeta_score(
                    y_val,
                    (val_prob >= threshold).astype(int),
                    beta=2,
                    zero_division=0,
                )
            else:
                threshold, validation_f2 = tune_threshold(y_val, val_prob)

            test_prob = positive_probability(model, X_test)
            metrics = calculate_metrics(y_test, test_prob, threshold)

            rows.append(
                {
                    "checkpoint_day": day,
                    "model": model_name,
                    "validation_f2": validation_f2,
                    "test_n": len(y_test),
                    "test_risk_prevalence": y_test.mean(),
                    **metrics,
                }
            )
            fitted[(day, model_name)] = model

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(results_dir / "model_metrics_all_weeks.csv", index=False)
    return metrics_df, fitted


def choose_best_configuration(metrics_df: pd.DataFrame) -> pd.Series:
    candidates = metrics_df.loc[
        metrics_df["model"] != "Majority baseline"
    ].copy()

    # Model/checkpoint selection must use validation results only.
    # The held-out test set is used once, for final reporting.
    candidates = candidates.sort_values(
        ["validation_f2", "checkpoint_day"],
        ascending=[False, True],
    )
    return candidates.iloc[0]


def plot_early_performance(
    metrics_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    nonbaseline = metrics_df[metrics_df["model"] != "Majority baseline"]

    for metric, label, filename in [
        ("recall", "Recall", "early_prediction_recall.png"),
        ("roc_auc", "ROC-AUC", "early_prediction_auc.png"),
    ]:
        plt.figure(figsize=(8, 5))
        for model_name, group in nonbaseline.groupby("model"):
            ordered = group.sort_values("checkpoint_day")
            plt.plot(
                ordered["checkpoint_day"],
                ordered[metric],
                marker="o",
                label=model_name,
            )
        plt.xlabel("Checkpoint day")
        plt.ylabel(label)
        plt.title(f"{label} across early prediction checkpoints")
        plt.ylim(0, 1.02)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=220)
        plt.close()


def plot_calibration(
    model: Pipeline,
    data: pd.DataFrame,
    split: SplitData,
    figures_dir: Path,
    title: str,
) -> None:
    numeric, categorical = get_feature_columns(data)
    X_test = data[numeric + categorical].iloc[split.test_idx]
    y_test = data["target_risk"].to_numpy()[split.test_idx]
    prob = positive_probability(model, X_test)

    frac_pos, mean_pred = calibration_curve(
        y_test, prob, n_bins=10, strategy="quantile"
    )

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.plot(mean_pred, frac_pos, marker="o", label=title)
    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed risk proportion")
    plt.title("Calibration on held-out presentations")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_best_model.png", dpi=220)
    plt.close()


def feature_family(column: str) -> str:
    demographic = {
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "date_registration",
        "code_module",
        "code_presentation",
        "module_presentation_length",
    }
    if column in demographic:
        return "demographic"
    if column.startswith(("vle_", "clicks_type_")):
        return "behavior"
    if column.startswith(("assessment_", "mean_score_type_")):
        return "assessment"
    return "other"


def run_ablation(
    data: pd.DataFrame,
    split: SplitData,
    results_dir: Path,
) -> pd.DataFrame:
    numeric, categorical = get_feature_columns(data)
    all_features = numeric + categorical

    family_map = {c: feature_family(c) for c in all_features}
    sets = {
        "demographics_only": [c for c in all_features if family_map[c] == "demographic"],
        "behavior_only": [c for c in all_features if family_map[c] == "behavior"],
        "assessment_only": [c for c in all_features if family_map[c] == "assessment"],
        "combined": all_features,
    }

    y = data["target_risk"].to_numpy()
    rows = []

    for set_name, features in sets.items():
        if not features:
            continue

        num = [c for c in features if c in numeric]
        cat = [c for c in features if c in categorical]

        model = Pipeline(
            steps=[
                ("preprocess", make_preprocessor(num, cat)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        X = data[features]
        model.fit(X.iloc[split.train_idx], y[split.train_idx])
        val_prob = positive_probability(model, X.iloc[split.val_idx])
        threshold, _ = tune_threshold(y[split.val_idx], val_prob)
        test_prob = positive_probability(model, X.iloc[split.test_idx])

        rows.append(
            {
                "feature_set": set_name,
                "n_features_before_encoding": len(features),
                **calculate_metrics(
                    y[split.test_idx],
                    test_prob,
                    threshold,
                ),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "ablation_results.csv", index=False)
    return out


def bootstrap_rate_ci(
    y_true: np.ndarray,
    pred: np.ndarray,
    metric: str,
    reps: int = BOOTSTRAP_REPS,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float]:
    rng = np.random.default_rng(random_state)
    values = []
    n = len(y_true)

    for _ in range(reps):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        yp = pred[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        if metric == "fnr":
            denom = fn + tp
            value = fn / denom if denom else np.nan
        elif metric == "fpr":
            denom = fp + tn
            value = fp / denom if denom else np.nan
        else:
            raise ValueError(metric)

        if not np.isnan(value):
            values.append(value)

    if not values:
        return np.nan, np.nan

    return tuple(np.quantile(values, [0.025, 0.975]))


def subgroup_error_analysis(
    model: Pipeline,
    data: pd.DataFrame,
    split: SplitData,
    threshold: float,
    results_dir: Path,
) -> pd.DataFrame:
    numeric, categorical = get_feature_columns(data)
    test = data.iloc[split.test_idx].copy()
    X_test = test[numeric + categorical]
    y_test = test["target_risk"].to_numpy()
    prob = positive_probability(model, X_test)
    pred = (prob >= threshold).astype(int)

    subgroup_attributes = [
        "gender",
        "disability",
        "highest_education",
        "age_band",
        "imd_band",
    ]

    rows = []

    for attribute in subgroup_attributes:
        if attribute not in test.columns:
            continue

        values = test[attribute].fillna("Missing").astype(str)

        for group_value in sorted(values.unique()):
            mask = values.eq(group_value).to_numpy()
            yt = y_test[mask]
            yp = pred[mask]

            total = len(yt)
            positives = int(yt.sum())
            negatives = total - positives

            if total < MIN_GROUP_TOTAL:
                continue
            if positives < MIN_GROUP_POSITIVES or negatives < MIN_GROUP_POSITIVES:
                continue

            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            fnr = fn / (fn + tp) if (fn + tp) else np.nan
            fpr = fp / (fp + tn) if (fp + tn) else np.nan
            fnr_low, fnr_high = bootstrap_rate_ci(yt, yp, "fnr")
            fpr_low, fpr_high = bootstrap_rate_ci(yt, yp, "fpr")

            rows.append(
                {
                    "attribute": attribute,
                    "group": group_value,
                    "support": total,
                    "risk_cases": positives,
                    "nonrisk_cases": negatives,
                    "fnr": fnr,
                    "fnr_ci_low": fnr_low,
                    "fnr_ci_high": fnr_high,
                    "fpr": fpr,
                    "fpr_ci_low": fpr_low,
                    "fpr_ci_high": fpr_high,
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["max_fnr_gap_within_attribute"] = out.groupby("attribute")["fnr"].transform(
            lambda s: s.max() - s.min()
        )
        out["max_fpr_gap_within_attribute"] = out.groupby("attribute")["fpr"].transform(
            lambda s: s.max() - s.min()
        )

    out.to_csv(results_dir / "subgroup_metrics.csv", index=False)
    return out


def compute_permutation_importance(
    model: Pipeline,
    data: pd.DataFrame,
    split: SplitData,
    results_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    numeric, categorical = get_feature_columns(data)
    features = numeric + categorical
    X_test = data[features].iloc[split.test_idx]
    y_test = data["target_risk"].to_numpy()[split.test_idx]

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    out = (
        pd.DataFrame(
            {
                "feature": features,
                "importance_mean": importance.importances_mean,
                "importance_sd": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    out.to_csv(results_dir / "feature_importance.csv", index=False)

    top = out.head(15).sort_values("importance_mean")
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance_mean"])
    plt.xlabel("Decrease in average precision after permutation")
    plt.title("Top permutation feature importance")
    plt.tight_layout()
    plt.savefig(figures_dir / "top_feature_importance.png", dpi=220)
    plt.close()

    return out


def sensitivity_fail_only(
    data: pd.DataFrame,
    split: SplitData,
    results_dir: Path,
) -> pd.DataFrame:
    # Exclude withdrawn students to compare Fail versus Pass/Distinction.
    subset_mask = data["final_result"].isin(["Fail", "Pass", "Distinction"])

    # Reset the row index so positional indices returned by GroupShuffleSplit
    # remain valid for .iloc after withdrawn records are removed.
    subset = data.loc[subset_mask].copy().reset_index(drop=True)

    # Recreate group split for this sensitivity population.
    local_split = make_group_splits(subset)

    numeric, categorical = get_feature_columns(subset)
    features = numeric + categorical
    y = subset["target_fail_only"].to_numpy()

    model = Pipeline(
        steps=[
            ("preprocess", make_preprocessor(numeric, categorical)),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    X = subset[features]
    model.fit(X.iloc[local_split.train_idx], y[local_split.train_idx])
    val_prob = positive_probability(model, X.iloc[local_split.val_idx])
    threshold, _ = tune_threshold(y[local_split.val_idx], val_prob)
    test_prob = positive_probability(model, X.iloc[local_split.test_idx])

    out = pd.DataFrame(
        [
            {
                "outcome_definition": "Fail vs Pass/Distinction; Withdrawn excluded",
                "test_n": len(local_split.test_idx),
                **calculate_metrics(
                    y[local_split.test_idx],
                    test_prob,
                    threshold,
                ),
            }
        ]
    )
    out.to_csv(results_dir / "sensitivity_fail_only.csv", index=False)
    return out


def save_split_audit(
    base: pd.DataFrame,
    split: SplitData,
    results_dir: Path,
) -> None:
    rows = []
    for split_name, indices in [
        ("train", split.train_idx),
        ("validation", split.val_idx),
        ("test", split.test_idx),
    ]:
        part = base.iloc[indices]
        rows.append(
            {
                "split": split_name,
                "students": len(part),
                "risk_prevalence": part["target_risk"].mean(),
                "presentations": part["presentation_group"].nunique(),
                "presentation_names": " | ".join(
                    sorted(part["presentation_group"].unique())
                ),
            }
        )
    pd.DataFrame(rows).to_csv(results_dir / "split_audit.csv", index=False)


def write_summary(
    results_dir: Path,
    best: pd.Series,
    subgroup: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    lines = [
        "OULAD EARLY-RISK ANALYSIS SUMMARY",
        "=" * 50,
        "",
        "Best configuration selected by validation F2:",
        f"Checkpoint day: {int(best['checkpoint_day'])}",
        f"Model: {best['model']}",
        f"Threshold: {best['threshold']:.3f}",
        f"Recall: {best['recall']:.4f}",
        f"Precision: {best['precision']:.4f}",
        f"F1: {best['f1']:.4f}",
        f"ROC-AUC: {best['roc_auc']:.4f}",
        f"PR-AUC: {best['pr_auc']:.4f}",
        f"Brier score: {best['brier']:.4f}",
        "",
    ]

    if not ablation.empty:
        lines.append("Ablation results:")
        for _, row in ablation.iterrows():
            lines.append(
                f"- {row['feature_set']}: recall={row['recall']:.4f}, "
                f"ROC-AUC={row['roc_auc']:.4f}, PR-AUC={row['pr_auc']:.4f}"
            )
        lines.append("")

    if not subgroup.empty:
        lines.append("Largest subgroup gaps:")
        gap = (
            subgroup.groupby("attribute")
            .agg(max_fnr_gap=("max_fnr_gap_within_attribute", "max"),
                 max_fpr_gap=("max_fpr_gap_within_attribute", "max"))
            .reset_index()
        )
        for _, row in gap.iterrows():
            lines.append(
                f"- {row['attribute']}: FNR gap={row['max_fnr_gap']:.4f}, "
                f"FPR gap={row['max_fpr_gap']:.4f}"
            )

    (results_dir / "run_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Folder containing the seven extracted OULAD CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("oulad_outputs"),
        help="Output directory for results and figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    results_dir = output_dir / "results"
    figures_dir = output_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")

    frames = read_required_files(data_dir)
    save_data_audit(frames, results_dir)

    base = make_static_base(frames)
    initial_split = make_group_splits(base)
    group_sets = presentation_group_sets(base, initial_split)

    checkpoint_data = {
        day: build_checkpoint_dataset(base, frames, day)
        for day in CHECKPOINT_DAYS
    }
    checkpoint_splits = {
        day: split_from_group_sets(data, group_sets)
        for day, data in checkpoint_data.items()
    }

    cohort_rows = []
    for day, data in checkpoint_data.items():
        split_day = checkpoint_splits[day]
        cohort_rows.append({
            "checkpoint_day": day,
            "eligible_students": len(data),
            "train_n": len(split_day.train_idx),
            "validation_n": len(split_day.val_idx),
            "test_n": len(split_day.test_idx),
            "risk_prevalence": data["target_risk"].mean(),
        })
    pd.DataFrame(cohort_rows).to_csv(
        results_dir / "checkpoint_cohort_audit.csv",
        index=False,
    )

    metrics_df, fitted = train_evaluate_all(
        checkpoint_data,
        checkpoint_splits,
        results_dir,
    )
    plot_early_performance(metrics_df, figures_dir)

    best = choose_best_configuration(metrics_df)
    best_day = int(best["checkpoint_day"])
    best_model_name = str(best["model"])
    best_threshold = float(best["threshold"])
    best_model = fitted[(best_day, best_model_name)]
    best_data = checkpoint_data[best_day]
    best_split = checkpoint_splits[best_day]
    save_split_audit(best_data, best_split, results_dir)

    plot_calibration(
        best_model,
        best_data,
        best_split,
        figures_dir,
        f"{best_model_name}, day {best_day}",
    )

    importance_df = compute_permutation_importance(
        best_model,
        best_data,
        best_split,
        results_dir,
        figures_dir,
    )

    subgroup_df = subgroup_error_analysis(
        best_model,
        best_data,
        best_split,
        best_threshold,
        results_dir,
    )

    ablation_df = run_ablation(
        best_data,
        best_split,
        results_dir,
    )

    sensitivity_fail_only(
        best_data,
        best_split,
        results_dir,
    )

    write_summary(
        results_dir,
        best,
        subgroup_df,
        ablation_df,
    )

    config = {
        "checkpoint_days": CHECKPOINT_DAYS,
        "random_state": RANDOM_STATE,
        "threshold_objective": f"F{PRIMARY_THRESHOLD_OBJECTIVE_BETA:g}",
        "best_checkpoint_day": best_day,
        "best_model": best_model_name,
        "best_threshold": best_threshold,
        "primary_label": "Fail or Withdrawn vs Pass or Distinction",
    }
    (results_dir / "analysis_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nAnalysis complete.")
    print(f"Best configuration: {best_model_name}, day {best_day}")
    print(f"Results: {results_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
