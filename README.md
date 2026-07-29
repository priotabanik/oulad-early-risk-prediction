# Landmark-Based Early Prediction of Academic Risk on OULAD

A reproducible research project on early prediction of **failure or withdrawal** in online learning. The study uses the Open University Learning Analytics Dataset (OULAD) and evaluates classical tabular models under temporally valid landmark cohorts and course-presentation-held-out testing.

## Research goal

The project asks how early academic risk can be predicted when:

- only information available by the prediction day is used;
- students who already withdrew are removed from later landmark cohorts;
- entire course presentations are held out for validation and testing;
- thresholds are selected on validation data rather than the test set;
- interpretability, calibration, subgroup errors, and intervention workload are reported alongside discrimination.

## Current primary result

On the primary held-out split, validation selected **gradient boosting at day 84**. The model achieved:

| Metric | Value |
|---|---:|
| Recall | 0.953 |
| Precision | 0.447 |
| F1 | 0.608 |
| ROC-AUC | 0.787 |
| PR-AUC | 0.740 |
| Brier score | 0.187 |
| Specificity | 0.247 |

The low validation-selected threshold identified most risk cases but also flagged many students who ultimately passed or earned distinction. This is why the project treats threshold choice as an intervention-policy decision rather than reporting recall alone.

## Repository structure

```text
.
├── code/
│   ├── oulad_complete_analysis.py
│   ├── oulad_overleaf_export.py
│   ├── oulad_robustness_analysis.py
│   └── oulad_robustness_export.py
├── data/
│   └── README.md
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── generated_*.tex
│   ├── figures/
│   └── results/
├── docs/
│   ├── REPRODUCIBILITY.md
│   ├── PAPER_COMPLETION_CHECKLIST.md
│   └── RESEARCH_LOG.md
├── requirements.txt
├── environment.yml
├── CITATION.cff
├── LICENSE
└── .gitignore
```

## Dataset

Download OULAD from the Open University or the UCI Machine Learning Repository. After extraction, place these files in `data/`:

```text
assessments.csv
courses.csv
studentAssessment.csv
studentInfo.csv
studentRegistration.csv
studentVle.csv
vle.csv
```

The raw CSV files are intentionally excluded from this repository. Please follow the dataset's original license and citation requirements.

## Reproduce the primary analysis

### 1. Create an environment

Using `pip`:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

### 2. Run the primary pipeline

```bash
python code/oulad_complete_analysis.py --data-dir data --output-dir outputs
```

### 3. Generate Overleaf-ready tables

```bash
python code/oulad_overleaf_export.py --output-dir outputs --paper-dir paper
```

## Run the advanced robustness analysis

This stage adds repeated presentation splits, bootstrap confidence intervals, capacity-aware Top-k alerting, threshold-burden curves, paired model comparisons, and outcome-specific analyses.

```bash
python code/oulad_robustness_analysis.py \
  --data-dir data \
  --output-dir outputs \
  --repeats 20 \
  --bootstrap-reps 1000
```

On Windows PowerShell, use one line:

```powershell
python code/oulad_robustness_analysis.py --data-dir data --output-dir outputs --repeats 20 --bootstrap-reps 1000
```

Then export the additional LaTeX tables:

```bash
python code/oulad_robustness_export.py --output-dir outputs --paper-dir paper
```

## Main methodological safeguards

- Time-dependent records are truncated before aggregation.
- `date_unregistration` is used only to define landmark eligibility and is never a predictor.
- Students who withdrew on or before a checkpoint are excluded from that checkpoint.
- Training, validation, and testing use disjoint course presentations.
- Model/checkpoint selection and threshold tuning use validation data only.
- PR-AUC is reported because risk prevalence is substantial and varies by checkpoint.
- Group error metrics include minimum-support rules and bootstrap uncertainty.
- Feature importance is interpreted as predictive attribution, not causality.

## Responsible-use statement

This project is a retrospective benchmark study. It does not demonstrate that deploying a model improves retention. Predictions should not be used for automated exclusion, grading, discipline, or reduction of student opportunities. Any real deployment would require human review, student consultation, intervention-effect evaluation, privacy governance, and ongoing subgroup monitoring.

## Paper status

The manuscript is an advanced research draft. The primary analysis is complete. The remaining submission-strengthening stage is the advanced robustness run described above, followed by final literature review, venue formatting, and independent methodological review.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Please also cite the original OULAD dataset paper.
