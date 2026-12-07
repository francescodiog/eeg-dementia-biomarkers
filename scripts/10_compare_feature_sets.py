"""Compare feature sets with the same classifier and validation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RESULTS
from src.evaluation import evaluate
from src.experiments import TASKS, build_models, load_features


def main():
    spectral, spectral_cols = load_features()
    aperiodic = pd.read_csv(RESULTS / "features_aperiodic.csv")
    aperiodic_cols = [c for c in aperiodic.columns if c not in ("participant_id", "group")]
    df = spectral.merge(aperiodic.drop(columns="group"), on="participant_id")

    sets = {
        "band powers (baseline)": spectral_cols,
        "aperiodic + alpha": aperiodic_cols,
        "combined": spectral_cols + aperiodic_cols,
    }
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        y = sub["group"].to_numpy()
        for name, cols in sets.items():
            res = evaluate(build_models()["logreg"], sub[cols].to_numpy(), y)
            rows.append({"task": task, "feature_set": name, "n_features": len(cols),
                         "bal_acc": res["balanced_accuracy"][0],
                         "bal_acc_std": res["balanced_accuracy"][1],
                         "auc": res["auc"][0]})
            print(f"{task:18s} {name:24s} bal.acc {res['balanced_accuracy'][0]:.2f}   "
                  f"AUC {res['auc'][0]:.2f}")

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "feature_set_comparison.csv", index=False)


if __name__ == "__main__":
    main()