# Reproducibility protocol

## Software

The reference environment uses Python 3.11 with pandas, NumPy, matplotlib, and scikit-learn. Exact minimum versions are listed in `requirements.txt` and `environment.yml`.

## Randomness

The primary pipeline uses a fixed seed. Model/checkpoint selection and threshold tuning use validation data only. The advanced robustness script evaluates repeated course-presentation splits and bootstrap uncertainty.

## Temporal validity

For each checkpoint:

1. VLE records are truncated to dates on or before the checkpoint.
2. Assessment submissions are restricted to submissions available by the checkpoint.
3. Assessments scheduled after the checkpoint are excluded where due-date metadata exist.
4. Students whose unregistration date is on or before the checkpoint are removed.
5. `date_unregistration` is excluded from model features.

## Evaluation validity

- Course presentations are disjoint across train, validation, and test sets.
- Preprocessing is fitted inside each training pipeline.
- Thresholds are selected on validation data using F2.
- The test set is reserved for final reporting.
- Repeated split results are reported as stability evidence, not pooled as independent student observations.

## Reproduction commands

Primary analysis:

```powershell
python code/oulad_complete_analysis.py --data-dir data --output-dir outputs
python code/oulad_overleaf_export.py --output-dir outputs --paper-dir paper
```

Advanced robustness:

```powershell
python code/oulad_robustness_analysis.py --data-dir data --output-dir outputs --repeats 20 --bootstrap-reps 1000
python code/oulad_robustness_export.py --output-dir outputs --paper-dir paper
```

## Expected primary files

- `outputs/results/model_metrics_all_weeks.csv`
- `outputs/results/split_audit.csv`
- `outputs/results/checkpoint_cohort_audit.csv`
- `outputs/results/ablation_results.csv`
- `outputs/results/subgroup_metrics.csv`
- `outputs/results/feature_importance.csv`
- `outputs/figures/*.png`

## Expected robustness files

- `outputs/results/repeated_split_metrics.csv`
- `outputs/results/repeated_split_summary.csv`
- `outputs/results/primary_test_bootstrap_ci.csv`
- `outputs/results/paired_model_differences.csv`
- `outputs/results/capacity_policy_results.csv`
- `outputs/results/threshold_burden_curve.csv`
- `outputs/results/outcome_specific_results.csv`
