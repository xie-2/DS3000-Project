DS3000 Group 04 — HELOC Credit Risk
We compare logistic regression, decision trees, random forests, XGBoost, and a neural network to predict whether a borrower will fall at least 90 days behind on payments within 24 months of opening a home equity line of credit. The target is RiskPerformance (1 = bad, 0 = good). The credit history data comes from the FICO HELOC dataset on OpenML.
Run the project
1. From the repository root, run python -m pip install -r requirements.txt.
2. Open [the project notebook](DS3000_Project_Group04.ipynb) using the same Python environment.
3. Restart the kernel and run all cells in order. The first setup cell restores data/heloc.arff if it is missing.
