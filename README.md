# Home Credit Default Risk

Data Science · Fall 2026  
Muhammad Ahmad (23F-0558) and Jahanzaib Ahmad (23F-0549)

Predict payment difficulties using the application table and the six phases in the assignment.

## Open the results

- `reports/Home_Credit_Report.pdf` contains the consolidated report and work distribution.
- `notebooks/Home_Credit.ipynb` walks through the analysis and displays the results. Open it with Jupyter and run all cells. Its default mode uses the supplied outputs and cleaned datasets.
- `reports/leaderboard.csv` contains full-precision results. The CSVs alongside it hold fold scores, missing percentages, correlations and coefficients.
- `data/cleaned_labelled.csv.gz` contains all labelled applications and a split column. `data/cleaned_unlabelled.csv.gz` contains the cleaned unlabelled applications. Both preserve missing values for fold-local processing.

## Setup and reproduction

Use Python 3.12. From the extracted project directory in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m notebook notebooks/Home_Credit.ipynb
```

For a fresh run, download the original Home Credit ZIP from the course Google Classroom. Extract **application_train.csv**, **application_test.csv** and **HomeCredit_columns_description.csv** directly into `data/`. Verify the labelled and unlabelled shapes are respectively 307,511 × 122 and 48,744 × 121. From the project root, run:

```powershell
.\.venv\Scripts\python run_project.py
```

The runner executes preparation, training-only exploration, modeling and report generation. The notebook can perform the same rebuild with `REBUILD = True`. The scripts use seed 42, all labelled rows, a stratified 70/15/15 split, and training-only five-fold stratified CV. Ridge C uses mean CV ROC-AUC. Each final classifier uses its own validation F1 cutoff. The unlabelled competition file contributes no performance estimates.

## Final leaderboard

| Model (original class frequencies) | CV ROC-AUC ± SD | Test ROC-AUC | P/R/F1 at 0.50 | Tuned cutoff | Tuned P/R/F1 | Log-loss | Brier |
|---|---:|---:|---|---:|---|---:|---:|
| Histogram gradient boosting | 0.7605 ± 0.0035 | 0.7651 | 0.616 / 0.019 / 0.036 | 0.1491 | 0.245 / 0.436 / 0.313 | 0.2443 | 0.0675 |
| Logistic, L2 C=0.01 | 0.7484 ± 0.0021 | 0.7503 | 0.472 / 0.009 / 0.018 | 0.1665 | 0.247 / 0.354 / 0.291 | 0.2484 | 0.0683 |
| Logistic, L2 C=100 | 0.7481 ± 0.0021 | 0.7500 | 0.475 / 0.010 / 0.020 | 0.1706 | 0.252 / 0.345 / 0.291 | 0.2485 | 0.0683 |
| Random forest, 40 trees | 0.7438 ± 0.0040 | 0.7476 | 0.000 / 0.000 / 0.000 | 0.1493 | 0.245 / 0.368 / 0.294 | 0.2507 | 0.0688 |
| Logistic, L1 C=0.002 | 0.7370 ± 0.0018 | 0.7414 | 0.545 / 0.002 / 0.003 | 0.1384 | 0.221 / 0.429 / 0.292 | 0.2510 | 0.0687 |
| Decision tree, depth 5 | 0.7215 ± 0.0030 | 0.7221 | 0.553 / 0.007 / 0.014 | 0.1316 | 0.204 / 0.434 / 0.277 | 0.2552 | 0.0696 |

## Repository and submission

`src/` holds the modular Python pipeline, `notebooks/` the viva walkthrough, `reports/` the consolidated PDF and supporting results, and `slides/` the presentation folder specified in the brief. The notebook and leaderboard support the live presentation.

Create the group GitHub repository and commit the source, notebook, report, results, README and pinned requirements. The supplied `.gitignore` excludes the entire `data/` directory. Each member should make their own contributions under their own account. Submit the repository URL, notebook/scripts, cleaned datasets and PDF through GCR.
