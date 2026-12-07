"""Nested cross-validation for every task and feature set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RESULTS
from src.experiments import TASKS, load_feature_sets
from src.nested import nested_evaluate


def main():
    df, sets = load_feature_sets()
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        y = sub["group"].to_numpy()
        for name, cols in sets.items():
            res = nested_evaluate(sub[cols].to_numpy(), y)
            rows.append({
                "task": task, "feature_set": name, "n_subjects": len(sub),
                "bal_acc": res["balanced_accuracy"][0],
                "bal_acc_std_over_repeats": res["balanced_accuracy"][1],
                "auc": res["auc"][0],
            })
            print(f"{task:18s} {name:24s} bal.acc {res['balanced_accuracy'][0]:.2f}   "
                  f"AUC {res['auc'][0]:.2f}")

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "nested_cv_results.csv", index=False)


if __name__ == "__main__":
    main()