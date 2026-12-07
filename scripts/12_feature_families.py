"""Which feature families drive each task? Each family is evaluated on its own."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RESULTS
from src.evaluation import evaluate
from src.experiments import TASKS, load_features

FAMILIES = {
    "delta": ["relpow_delta_"],
    "theta": ["relpow_theta_"],
    "alpha": ["relpow_alpha_"],
    "beta": ["relpow_beta_"],
    "gamma": ["relpow_gamma_"],
    "theta/alpha ratio": ["theta_alpha_"],
    "spectral entropy": ["spec_entropy_"],
    "beta + gamma": ["relpow_beta_", "relpow_gamma_"],
}


def main():
    df, _ = load_features()
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        y = sub["group"].to_numpy()
        for family, prefixes in FAMILIES.items():
            cols = [c for c in df.columns if c.startswith(tuple(prefixes))]
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000),
            )
            res = evaluate(model, sub[cols].to_numpy(), y)
            rows.append({"task": task, "family": family, "n_features": len(cols),
                         "bal_acc": res["balanced_accuracy"][0],
                         "auc": res["auc"][0]})

    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / "feature_family_results.csv", index=False)
    print(out.pivot(index="family", columns="task", values="bal_acc")[list(TASKS)])


if __name__ == "__main__":
    main()