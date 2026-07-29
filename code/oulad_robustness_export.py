"""Export advanced OULAD robustness results into Overleaf-ready LaTeX."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def esc(value: object) -> str:
    text = str(value)
    for old, new in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]:
        text = text.replace(old, new)
    return text


def dec(x: float, digits: int = 3) -> str:
    return "--" if pd.isna(x) else f"{float(x):.{digits}f}"


def pct(x: float, digits: int = 1) -> str:
    return "--" if pd.isna(x) else f"{100 * float(x):.{digits}f}\\%"


def write_split_table(results: Path, paper: Path) -> None:
    df = pd.read_csv(results / "repeated_split_summary.csv")
    selected = df[df["metric"].isin(["roc_auc", "pr_auc", "recall", "precision", "brier"])]
    labels = {
        "roc_auc": "ROC--AUC",
        "pr_auc": "PR--AUC",
        "recall": "Recall",
        "precision": "Precision",
        "brier": "Brier",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Performance across repeated presentation-level splits at day 84. Intervals are empirical 2.5th--97.5th percentiles across splits.}",
        r"\label{tab:split-stability}",
        r"\small",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Model & Metric & Mean & SD & 95\% split interval \\",
        r"\midrule",
    ]
    previous = None
    for _, row in selected.sort_values(["model", "metric"]).iterrows():
        if previous is not None and row["model"] != previous:
            lines.append(r"\midrule")
        lines.append(
            f"{esc(row['model'])} & {labels[row['metric']]} & "
            f"{dec(row['mean'])} & {dec(row['sd'])} & "
            f"[{dec(row['ci_low'])}, {dec(row['ci_high'])}] \\\\"
        )
        previous = row["model"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "generated_split_stability_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_capacity_table(results: Path, paper: Path) -> None:
    df = pd.read_csv(results / "capacity_policy_results.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Capacity-aware Top-$k$ alert policies for the day-84 gradient-boosting model.}",
        r"\label{tab:capacity}",
        r"\small",
        r"\begin{tabular}{ccccc}",
        r"\toprule",
        r"Flagged & Recall & Precision & Risk found & Non-risk flagged \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"{pct(row['capacity_fraction'], 0)} & {pct(row['recall'])} & "
            f"{pct(row['precision'])} & {int(row['risk_cases_captured'])} & "
            f"{int(row['nonrisk_students_flagged'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (paper / "generated_capacity_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bootstrap_table(results: Path, paper: Path) -> None:
    df = pd.read_csv(results / "primary_test_bootstrap_ci.csv")
    wanted = df[df["metric"].isin(["recall", "precision", "f1", "roc_auc", "pr_auc", "brier", "specificity"])]
    labels = {
        "recall": "Recall",
        "precision": "Precision",
        "f1": "$F_1$",
        "roc_auc": "ROC--AUC",
        "pr_auc": "PR--AUC",
        "brier": "Brier",
        "specificity": "Specificity",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Bootstrap confidence intervals on the primary held-out presentation split.}",
        r"\label{tab:bootstrap-ci}",
        r"\small",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Model & Metric & Estimate & 95\% bootstrap CI \\",
        r"\midrule",
    ]
    previous = None
    for _, row in wanted.sort_values(["model", "metric"]).iterrows():
        if previous is not None and row["model"] != previous:
            lines.append(r"\midrule")
        lines.append(
            f"{esc(row['model'])} & {labels[row['metric']]} & {dec(row['estimate'])} & "
            f"[{dec(row['ci_low'])}, {dec(row['ci_high'])}] \\\\"
        )
        previous = row["model"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "generated_bootstrap_ci_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outcome_table(results: Path, paper: Path) -> None:
    df = pd.read_csv(results / "outcome_specific_results.csv")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Outcome-specific day-84 prediction on held-out presentations.}",
        r"\label{tab:outcome-specific}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Outcome & Model & Prevalence & Recall & Precision & ROC--AUC & PR--AUC \\",
        r"\midrule",
    ]
    previous = None
    for _, row in df.sort_values(["task", "model"]).iterrows():
        if previous is not None and row["task"] != previous:
            lines.append(r"\midrule")
        lines.append(
            f"{esc(row['task'])} & {esc(row['model'])} & {pct(row['test_prevalence'])} & "
            f"{pct(row['recall'])} & {pct(row['precision'])} & "
            f"{dec(row['roc_auc'])} & {dec(row['pr_auc'])} \\\\"
        )
        previous = row["task"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "generated_outcome_specific_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()
    results = args.output_dir / "results"
    paper = args.paper_dir
    paper.mkdir(parents=True, exist_ok=True)

    required = [
        "repeated_split_summary.csv",
        "capacity_policy_results.csv",
        "primary_test_bootstrap_ci.csv",
        "outcome_specific_results.csv",
    ]
    missing = [name for name in required if not (results / name).exists()]
    if missing:
        raise FileNotFoundError("Run oulad_robustness_analysis.py first. Missing: " + ", ".join(missing))

    write_split_table(results, paper)
    write_capacity_table(results, paper)
    write_bootstrap_table(results, paper)
    write_outcome_table(results, paper)

    source_figures = args.output_dir / "figures"
    destination_figures = paper / "figures"
    destination_figures.mkdir(parents=True, exist_ok=True)
    for filename in [
        "capacity_precision_recall.png",
        "threshold_alert_burden.png",
        "split_stability_roc_auc.png",
        "split_stability_pr_auc.png",
        "split_stability_recall.png",
    ]:
        source = source_figures / filename
        if source.exists():
            shutil.copy2(source, destination_figures / filename)

    print(f"Robustness LaTeX files and figures written to: {paper.resolve()}")


if __name__ == "__main__":
    main()
