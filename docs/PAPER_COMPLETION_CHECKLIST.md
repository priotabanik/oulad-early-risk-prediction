# Paper completion checklist

## Completed

- [x] Verified OULAD tables and outcome categories
- [x] Defined failure-or-withdrawal composite risk outcome
- [x] Constructed day 14, 28, 56, and 84 features
- [x] Removed already-observed withdrawals from later landmark cohorts
- [x] Used course-presentation-disjoint train, validation, and test sets
- [x] Compared baseline, logistic regression, decision tree, random forest, and gradient boosting
- [x] Tuned thresholds on validation data only
- [x] Reported ROC-AUC, PR-AUC, Brier score, precision, recall, specificity, FNR, and FPR
- [x] Conducted feature-family ablation
- [x] Conducted permutation-importance analysis
- [x] Conducted subgroup error audit with bootstrap intervals
- [x] Conducted fail-only sensitivity analysis
- [x] Produced initial Overleaf manuscript and figures
- [x] Added reproducibility and responsible-use statements
- [x] Added a current related-work section, including directly overlapping 2026 work

## Run next

- [ ] Run 20 repeated presentation splits
- [ ] Run 1,000-replicate bootstrap confidence intervals
- [ ] Run paired gradient-boosting versus logistic-regression comparisons
- [ ] Run capacity-aware Top-5%, Top-10%, Top-20%, Top-30%, Top-40%, and Top-50% policies
- [ ] Run threshold-versus-alert-burden analysis
- [ ] Run separate later-withdrawal and failure analyses
- [ ] Export robustness tables into Overleaf
- [ ] Interpret split-stability and capacity results in Results and Discussion

## Before submission

- [ ] Add author email and final affiliation
- [ ] Choose a target venue and apply its template/page limit
- [ ] Verify every citation and BibTeX entry
- [ ] Compile with no warnings affecting content or references
- [ ] Check every table and figure against source CSVs
- [ ] Add a data-access date and dataset license statement
- [ ] Add a repository URL and versioned release/DOI
- [ ] Request independent review from a faculty member or experienced researcher
- [ ] Revise claims to match the robustness findings
- [ ] Proofread for grammar, notation, and consistent terminology
- [ ] Confirm whether institutional ethics review or exemption documentation is required
