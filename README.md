# DS3000 Group 04 — HELOC Credit Risk

Can a classifier tell Bad from Good home-equity line of credit (HELOC) records using credit-bureau history? The target is `RiskPerformance` (1 = Bad, the positive class; 0 = Good) from the FICO HELOC dataset ([OpenML 45023](https://www.openml.org/d/45023)).

All models share one frozen 60/20/20 split, the same preprocessing (special-code indicators, training-median imputation, scaling) and validation ROC AUC as the selection metric:

- **Stage 1 baselines:** majority dummy, logistic regression, RBF SVM, k-nearest neighbours
- **Stage 2:** decision tree, random forest, XGBoost and an MLP (296 tuned configurations in total), plus a preprocessing ablation and a paired-bootstrap finalist rule
- **Stage 3:** the locked finalist (logistic regression, C = 0.1) and every other model scored once on the untouched test set, with test-set bootstrap intervals, PCA / K-means, a failure-regime analysis and a robustness stress test

## Repository

| Path | Contents |
|---|---|
| `DS3000_Project_Group04.ipynb` | The executed project notebook: every figure and table (Figures 1–16, Tables 1–20) |
| `artifacts/stage2_locked/` | Saved fitted pipelines (`finalist.pkl.gz`, `all_models.pkl.gz`), metadata, HPO logs, validation scores, ablation |
| `artifacts/stage3_final/` | Cached test predictions and every Stage 3 table as CSV |
| `smoke_test.py` | Reloads the saved models and reproduces the cached validation and test scores, without training |
| `data/` | `heloc.arff` and the frozen split `split_indices.csv` (see [data/README.md](data/README.md)) |
| `requirements.txt` | Pinned environment |

## Reproduce

1. Use Python 3.13 (3.11 or newer is required by numpy 2.4), then from the repository root run `python -m pip install -r requirements.txt`.
2. Quick check without training: `python smoke_test.py` (add `--row 12` to see the finalist's prediction and top contributions for one test record).
3. Full run: open the notebook in the same environment, restart the kernel and run all cells in order. The first cell restores `data/heloc.arff` if it is missing. A full run takes about 4 minutes on a laptop (most of it is the Stage 2 search) and rewrites `artifacts/`.

The committed outputs and `artifacts/` were produced by one top-to-bottom run (the commit and runtime are printed in section 3.7). Logistic regression, SVM, KNN, the decision tree and the MLP reproduce exactly across machines. Random forest and XGBoost scores can differ in the fourth decimal between platforms (for example Colab on Linux x86 vs. macOS on ARM) even with the same package versions. The saved pickles are the reference: `smoke_test.py` checks that they reproduce the cached scores.
