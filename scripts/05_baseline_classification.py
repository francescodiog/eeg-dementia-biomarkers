"""Baseline classifiers on subject-level spectral features."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RESULTS
from src.evaluation import evaluate
from src.experiments import TASKS, build_models, load_features


def main():
    df, feature_cols = load_features()
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        X, y = sub[feature_cols].to_numpy(), sub["group"].to_numpy()
        for name, model in build_models().items():
            res = evaluate(model, X, y)
            rows.append({
                "task": task, "model": name, "n_subjects": len(sub),
                "bal_acc_mean": res["balanced_accuracy"][0], "bal_acc_std": res["balanced_accuracy"][1],
                "auc_mean": res["auc"][0], "auc_std": res["auc"][1],
            })
            print(f"{task:18s} {name:14s} bal.acc {res['balanced_accuracy'][0]:.2f} "
                  f"± {res['balanced_accuracy'][1]:.2f}   AUC {res['auc'][0]:.2f} ± {res['auc'][1]:.2f}")

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "baseline_results.csv", index=False)


if __name__ == "__main__":
    main()