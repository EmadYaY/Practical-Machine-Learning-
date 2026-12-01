# Task-02: Polynomial Regression on NVD Data

[Persian - پارسی](README_task02_fa.md)

## Reference Report

The following report is provided as a reference for this assignment:

[View the Reference Report (Google Drive)](https://drive.google.com/file/d/1yAF7qt2pRg7fQrUhiz-LhpZZaWgVrUTm/)

My CVEs:
[CVE-2024-5598](https://www.cve.org/CVERecord?id=CVE-2024-5598)
[Wordfence](https://www.wordfence.com/threat-intel/vulnerabilities/researchers/emad)


Polynomial regression applied to the National Vulnerability Database (NVD) in two experiments: **Part A** predicts the number of CVEs published per month from the month index (one feature, noisy trend, degrees 1-13 plus Ridge), and **Part B** predicts the CVSS 3.1 base score from the eight base metrics (146,690 CVEs, degrees 1-4, with 5-6 checked separately). MSE, RMSE, MAE, MAPE and R² are reported for train, validation and test, together with bar charts and the coefficients of the fitted equations.

The assignment asked for polynomial regression on a dataset with MSE, MAE, MAP(E) and R², a bar chart and the coefficients. I read "MAP" as MAPE, as in the lecture slides.

Data: NVD CVE JSON 2.0 yearly feeds (https://nvd.nist.gov/vuln/data-feeds). Scoring: FIRST, *CVSS v3.1 Specification Document* (https://www.first.org/cvss/v3.1/specification-document). The raw files (about 120 MB) are not stored in this repository; the notebook downloads them. Please check NVD's own terms of use before redistributing the data.

## Two experiments

| | Part A: monthly CVE count | Part B: CVSS 3.1 base score |
|---|---|---|
| Target | CVEs published per month | base score (0-10) |
| Features | month index `t` (1 feature) | AV, AC, PR, UI, S, C, I, A (ordinal codes) |
| Samples | 96 months (2017-01 to 2024-12) | 146,690 CVEs (CVE-ID years 2019-2024) |
| Relationship | noisy, accelerating trend | exact deterministic formula |
| Degrees | 1-13, Ridge on degree 13 | 1-4 (5-6 in a separate check) |
| Split | train 2017-22 (72) / validation 2023 (12) / test 2024 (12) | train 2019-22 (79,037) / validation 2023 (30,056) / test 2024 (37,597) |
| Selected model | degree 2 (validation RMSE 140.0) | degree 4 (validation RMSE 0.0125) |
| What it shows | under/over-fitting, Ridge, failed extrapolation | approximation of a known formula; one discontinuity |

Part A matches the lecture (one feature, noise, degree sweep, overfitting). Part B is a second experiment; its target is a fixed function of its inputs, so a high R² means the polynomial approximates the CVSS formula, not that it found something new.

## Protocol (both parts)

- Chronological split, never random.
- Model: `StandardScaler -> PolynomialFeatures(d) -> LinearRegression`; Ridge (degree 13, alpha from `logspace(-4, 3, 15)`) has a second `StandardScaler` after the polynomial step.
- Degree and alpha are chosen only by validation RMSE; the chosen model is refitted on train+validation and evaluated once on the test year.
- Baseline: always predict the training mean.
- Every number in the report comes from the logs of one run (`%%steplog` saves each cell's printed output).

## Repository layout

```
Task02_Polynomial_Regression_NVD.ipynb   notebook with explanations and the outputs of my Colab run
outputs/A_monthly_cve_counts/            figures/ and tables/ of Part A
outputs/B_cvss_scores/                   figures/ and tables/ of Part B
logs/ALL_STEPS_20261129_103810.txt       master log of the run shown in the notebook
tools/make_latex_assets.py               turns the outputs into LaTeX tables, equations and number macros
tools/cvss_demo.py                       exact CVSS 3.1 formula vs. my degree-4 model, using only the saved coefficients
report/report_task02_fa.pdf              the report (Persian, LaTeX)
```

## Notebook steps

| Step | What it does |
|---|---|
| S1-S4 | Drive paths, `%%steplog` logging, environment report, helper functions, raw NVD files |
| A3-A4 | count CVEs per publication month, build the 96-month series, chronological split, plot |
| A5-A6 | degrees 1-13 + Ridge + baseline; bar charts and RMSE-versus-degree plot |
| A7-A9 | fitted curves, equations and condition numbers, month-by-month error analysis |
| B3-B4 | extract CVSS 3.1 metrics, ordinal coding, consistency checks, split |
| B5-B6 | degrees 1-4 + baseline; bar charts and RMSE-versus-degree plot |
| B7-B7b | equations and coefficients (326 independent terms for degree 4); degrees 5 and 6 |
| B8-B9 | diagnostics on the test set, error analysis, summary |
| Z | builds the LaTeX report pack |

## Results

**Part A, test set 2024 (fit on 2017-2023)**

| Model | MSE | RMSE | MAE | MAPE (%) | R² |
|---|---|---|---|---|---|
| Mean baseline | 3.333e+06 | 1826 | 1701 | 49.38 | -6.580 |
| Degree 1 | 1.236e+06 | 1112 | 899.1 | 24.51 | -1.812 |
| **Degree 2 (selected)** | 7.198e+05 | 848.4 | 604.4 | 15.96 | -0.637 |
| Degree 3 | 5.956e+05 | 771.7 | 524.7 | 13.90 | -0.355 |
| Degree 6 | 5.586e+05 | 747.4 | 491.3 | 13.36 | -0.271 |
| Degree 13 | 2.194e+09 | 4.684e+04 | 2.735e+04 | 797.2 | -4989 |
| Ridge, degree 13 (alpha 31.6) | 5.231e+05 | 723.2 | 488.2 | 13.12 | -0.190 |

**Part B, test set 2024 (fit on 2019-2023)**

| Model | MSE | RMSE | MAE | MAPE (%) | R² |
|---|---|---|---|---|---|
| Mean baseline | 2.9248 | 1.7102 | 1.4539 | 23.98 | -0.0141 |
| Degree 1 | 0.2425 | 0.4924 | 0.3413 | 5.985 | 0.9159 |
| Degree 2 | 0.0212 | 0.1458 | 0.0975 | 1.582 | 0.9926 |
| Degree 3 | 0.0018 | 0.0419 | 0.0156 | 0.2385 | 0.9994 |
| **Degree 4 (selected)** | 8.222e-04 | 0.0287 | 0.0081 | 0.1255 | 0.9997 |

**Part B, degrees 4-6 with the same protocol**

| Degree | Independent terms (train fit) | Validation RMSE | Test RMSE |
|---|---|---|---|
| 4 | 326 | 0.0125 | 0.0287 |
| 5 | 642 | 0.0170 | 0.0256 |
| 6 | 860 (863 distinct training vectors) | 3.851 | 78.05 |

Selected equations are in `outputs/*/tables/` (`equations.txt`, `equations_degree1_and_2.txt`, `coefficients_degree2.csv`, `coefficients_degree4.csv`).

### Figures

| | |
|---|---|
| ![series](outputs/A_monthly_cve_counts/figures/monthly_counts_split.png) | ![rmse A](outputs/A_monthly_cve_counts/figures/rmse_vs_degree.png) |
| Part A: monthly CVE series and the chronological split | Part A: RMSE versus degree (log axis) |
| ![curves](outputs/A_monthly_cve_counts/figures/fitted_curves.png) | ![bar A](outputs/A_monthly_cve_counts/figures/bar_metrics_test.png) |
| Part A: fitted curves; the grey band is the 2023-2024 forecast | Part A: test metrics of all models |
| ![rmse B](outputs/B_cvss_scores/figures/rmse_vs_degree.png) | ![diag](outputs/B_cvss_scores/figures/diagnostics_selected_model.png) |
| Part B: RMSE versus degree | Part B: actual vs predicted and residuals on the test set |

## Findings

- **Part A.** Degree 2 is the best trade-off for a noisy, accelerating trend. Overfitting starts at degree 5 on validation, degrees 6-13 are worse than the baseline there, and on the 2024 test year degrees 10-13 are 6.6 to 26.6 times worse than the baseline. R² is negative for every model because the 2024 mean (3328) is far above the training mean (1502); read it together with RMSE and MAE. Ridge controls the degree-13 blow-up (test RMSE 723.2), but its validation RMSE (336.5) is worse than degree 2 (140.0), so degree 2 stays selected and Ridge's better test error is only an after-the-fact observation. Degree 2 under-predicts 11 of 12 test months, and May 2024 alone is 59.76 % of the test squared error.
- **Part B.** Degree 4 approximates the CVSS formula to within RMSE 0.0287 (baseline 1.7102). This is an approximation of a known formula, not the discovery of an unknown relationship. One test record with score 0 (the formula is discontinuous at Impact <= 0, and no such record is in train+validation) gives 46.6 % of the test squared error; the 283 test rows with unseen metric vectors give 53.9 %; the 10 worst vectors give 68.8 %. Degree 5 has a slightly lower test RMSE than degree 4 but a higher validation RMSE, so the selection stays; degree 6 almost interpolates the training vectors and fails.

## Limitations

One chronological split per experiment and no confidence intervals; only 12 validation and 12 test months in Part A (and a regime change in 2024); in Part B only 1,179 distinct metric vectors exist, so the test set mostly contains vectors seen in training (99.25 %); ordinal coding assumes equal spacing between levels, so single coefficients should not be interpreted; NVD records change after publication, so the data is a snapshot.

## How to run

Open `Task02_Polynomial_Regression_NVD.ipynb` in Google Colab, choose *Runtime -> Run all* and approve the Drive connection once. Run top to bottom. The first run takes a few minutes and creates `MyDrive/CVE_PolyReg_Combined/`; the notebook downloads the 2016-2024 NVD feeds (or copies them from earlier Drive folders if they exist). Requirements: Python 3, numpy, pandas, scipy, scikit-learn, matplotlib, ijson, requests, tqdm.

By: Fazel Mohammad Ali Pour
