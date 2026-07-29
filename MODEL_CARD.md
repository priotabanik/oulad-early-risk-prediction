# Model card: OULAD academic-risk benchmark

## Model purpose

Research-only early-warning benchmark for predicting a composite final outcome of `Fail` or `Withdrawn` among students who remain registered at a specified course checkpoint.

## Intended users

Researchers and students studying learning analytics, educational data mining, model evaluation, and responsible AI.

## Out-of-scope uses

- automated exclusion or denial of educational opportunity;
- grading, discipline, admissions, or financial-aid decisions;
- direct deployment without institutional validation;
- causal explanation of why a student is at risk;
- use outside OULAD-like contexts without external validation.

## Data

OULAD student demographics, course registrations, assessment records, course metadata, and VLE interactions. The dataset is de-identified but contains sensitive educational attributes.

## Prediction checkpoints

Days 14, 28, 56, and 84. Students already withdrawn on or before a checkpoint are excluded at that checkpoint.

## Primary evaluation

Course presentations are disjoint across training, validation, and testing. Thresholds are selected on validation data using F2. The primary test split contains four held-out presentations.

## Known limitations

- Historical distance-learning data from 2013–2014.
- Composite failure/withdrawal outcome combines different processes.
- Observational predictors are not causal explanations.
- Subgroup categories are coarse and intersectional groups may be small.
- A low threshold can create a very high false-positive and advising burden.
- Model performance can vary across held-out course-presentation assignments.

## Fairness considerations

The repository reports subgroup FNR and FPR with support rules and bootstrap uncertainty. Similar FNRs do not imply overall fairness, particularly when FPRs and alert rates differ substantially. A real intervention must also be evaluated for benefit, burden, accessibility, and student experience.

## Human oversight

Any operational use would require trained advisors, a documented override process, periodic review, and evidence that outreach improves outcomes without stigmatizing students.
