"""Sensitivity check: is the beta/gamma signal confined to peripheral channels?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RESULTS
from src.evaluation import evaluate
from src.experiments import TASKS, build_models, load_features

PERIPHERAL = ["Fp1", "Fp2", "F7", "F8", "T3", "T4", "T5", "T6"]
CENTRAL = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz"]
CHANNEL_SETS = {"all": PERIPHERAL + CENTRAL, "central": CENTRAL, "peripheral": PERIPHERAL}


def columns(df, prefixes, channels):
    return [c for c in df.columns
            if c.startswith(tuple(prefixes)) and c.rsplit("_", 1)[1] in channels]


def family_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000),
    )


ANALYSES = {
    "beta + gamma": (["relpow_beta_", "relpow_gamma_"], family_model),
    "all band-power features": (["relpow_", "theta_alpha_", "spec_entropy_"],
                                lambda: build_models()["logreg"]),
}


def main():
    df, _ = load_features()
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        y = sub["group"].to_numpy()
        for analysis, (prefixes, make_model) in ANALYSES.items():
            for set_name, channels in CHANNEL_SETS.items():
                cols = columns(df, prefixes, channels)
                res = evaluate(make_model(), sub[cols].to_numpy(), y)
                rows.append({
                    "task": task, "analysis": analysis, "channels": set_name,
                    "n_features": len(cols),
                    "bal_acc": res["balanced_accuracy"][0], "auc": res["auc"][0],
                })
                print(f"{task:18s} {analysis:24s} {set_name:11s} "
                      f"bal.acc {res['balanced_accuracy'][0]:.2f}")
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "muscle_artifact_check.csv", index=False)

    # Distribution of gamma at T3 (the channel flagged in two contrasts) vs Cz
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, ch in zip(axes, ["T3", "Cz"]):
        sns.stripplot(data=df, x="group", y=f"relpow_gamma_{ch}",
                      order=["CN", "AD", "FTD"], ax=ax, size=5)
        ax.set_title(f"log10 relative gamma power, {ch}")
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(RESULTS / "gamma_T3_vs_Cz.png", dpi=200)
    print(df.nlargest(5, "relpow_gamma_T3")[["participant_id", "group", "relpow_gamma_T3"]])
    plt.show()


if __name__ == "__main__":
    main()