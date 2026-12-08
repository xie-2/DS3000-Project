"""Smoke test for the DS3000 Group 04 HELOC project.

Reloads the saved, already-fitted pipelines from artifacts/ and checks that they
reproduce the validation and test scores cached by the notebook. Nothing is
trained. Run from the repository root:

    python smoke_test.py            # verify every saved model
    python smoke_test.py --row 12   # also explain one test record with the finalist

Exit code 0 means every check passed.
"""
import argparse
import gzip
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
LOCKED = ROOT / "artifacts" / "stage2_locked"
FINAL = ROOT / "artifacts" / "stage3_final"
TARGET = "RiskPerformance"


def load_data():
    """Same loading and cleaning rules as notebook sections 1.2-1.4."""
    raw, _ = arff.loadarff(ROOT / "data" / "heloc.arff")
    df = pd.DataFrame(raw)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
    df[TARGET] = 1 - df[TARGET].astype(int)          # 1 = Bad (positive class)
    empty = df.drop(columns=[TARGET]).eq(-9).all(axis=1)
    return df.loc[~empty].drop_duplicates().reset_index(drop=True)


def scores(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", type=int, default=None, help="position (0-based) of a test record to explain")
    args = parser.parse_args()

    with gzip.open(LOCKED / "all_models.pkl.gz", "rb") as f:
        payload = pickle.load(f)
    with gzip.open(LOCKED / "finalist.pkl.gz", "rb") as f:
        finalist_payload = pickle.load(f)
    meta, models = payload["metadata"], payload["models"]
    finalist_name = meta["finalist"]

    md5 = hashlib.md5((ROOT / "data" / "heloc.arff").read_bytes()).hexdigest()
    assert md5 == meta["data_md5"], "data/heloc.arff differs from the file the models were trained on"
    split_file = ROOT / meta["split_file"]
    assert hashlib.sha256(split_file.read_bytes()).hexdigest() == meta["split_sha256"], "split file changed"

    df = load_data()
    split = pd.read_csv(split_file, index_col=0)["split"]
    assert split.index.equals(df.index), "frozen split does not match the cleaned data"
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_val, y_val = X[split == "validation"], y[split == "validation"]
    X_test, y_test = X[split == "test"], y[split == "test"]
    assert list(X.columns) == meta["raw_feature_names"]

    saved_val = pd.read_csv(LOCKED / "validation_scores.csv", index_col=0)
    saved_test = pd.read_csv(FINAL / "test_predictions.csv", index_col=0)
    saved_table = pd.read_csv(FINAL / "final_test_comparison.csv", index_col=0)

    rows = []
    for name, model in models.items():
        v, t = scores(model, X_val), scores(model, X_test)
        np.testing.assert_allclose(v, saved_val.loc[X_val.index, name], rtol=1e-6, atol=1e-7,
                                   err_msg=f"{name}: validation scores differ from the saved run")
        np.testing.assert_allclose(t, saved_test.loc[X_test.index, f"{name} score"], rtol=1e-6, atol=1e-7,
                                   err_msg=f"{name}: test scores differ from the saved run")
        np.testing.assert_array_equal(model.predict(X_test), saved_test.loc[X_test.index, f"{name} prediction"])
        test_auc = roc_auc_score(y_test, t)
        np.testing.assert_allclose(test_auc, saved_table.loc[name, "Test AUC"], atol=1e-10, rtol=0)
        rows.append({"Model": name, "Finalist": name == finalist_name,
                     "Validation AUC": roc_auc_score(y_val, v), "Test AUC": test_auc})
    np.testing.assert_allclose(scores(finalist_payload["model"], X_test), scores(models[finalist_name], X_test),
                               rtol=1e-6, atol=1e-7)

    print(pd.DataFrame(rows).set_index("Model").sort_values("Validation AUC", ascending=False).round(4).to_string())
    print(f"\nSMOKE TEST PASSED: {len(models)} saved pipelines reproduce the cached validation and test "
          f"scores exactly; locked finalist = {finalist_name} ({meta['finalist_trial']}).")

    if args.row is not None:
        record = X_test.iloc[[args.row]]
        model = models[finalist_name]
        p_bad = float(model.predict_proba(record)[0, 1])
        print(f"\nTest record {record.index[0]} (position {args.row}): true label "
              f"{'Bad' if y_test.iloc[args.row] else 'Good'}, predicted P(Bad) = {p_bad:.3f} "
              f"-> {'Bad' if p_bad >= 0.5 else 'Good'}")
        est = model.named_steps["model"]
        if hasattr(est, "coef_"):
            z = model.named_steps["prep"].transform(record)[0]
            contrib = pd.Series(est.coef_[0] * z, index=meta["processed_feature_names"])
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
            print("Largest contributions to the log-odds of Bad (coefficient x standardised value):")
            print(top.round(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
