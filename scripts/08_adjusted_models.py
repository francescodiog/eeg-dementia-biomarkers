"""Do the EEG features carry information beyond age and sex?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RESULTS, load_participants
from src.evaluation import evaluate
from src.experiments import TASKS, build_models, load_features

K = 20
N_DRAWS = 30


def add_covariates(df):
    meta = load_participants()[["participant_id", "Age", "Gender"]]
    df = df.merge(meta, on="participant_id")
    df["male"] = df["Gender"].astype(str).str.upper().str.startswith("M").astype(int)
    return df


def adjusted_model(n_eeg):
    """EEG features are selected inside each fold; age and sex are always kept."""
    return make_pipeline(
        StandardScaler(),
        ColumnTransformer([
            ("eeg", SelectKBest(f_classif, k=K), list(range(n_eeg))),
            ("cov", "passthrough", [n_eeg, n_eeg + 1]),
        ]),
        LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000),
    )


def sex_balanced_eval(sub, eeg_cols, groups, n_draws=N_DRAWS):
    """Subsample so that every group has the same number of males and females."""
    counts = sub.groupby(["group", "male"]).size().unstack(fill_value=0)
    n_per_sex = counts.min(axis=0)  # smallest group count for each sex
    scores = []
    for seed in range(n_draws):
        rng = np.random.default_rng(seed)
        idx = []
        for g in groups:
            for sex in (0, 1):
                pool = sub.index[(sub["group"] == g) & (sub["male"] == sex)]
                idx += list(rng.choice(pool, n_per_sex[sex], replace=False))
        bal = sub.loc[idx]
        res = evaluate(build_models()["logreg"], bal[eeg_cols].to_numpy(),
                       bal["group"].to_numpy(), n_repeats=2, seed=seed)
        scores.append(res["balanced_accuracy"][0])
    return np.mean(scores), np.std(scores), int(n_per_sex.sum()) * len(groups)


def main():
    df, eeg_cols = load_features()
    df = add_covariates(df)
    cov_cols = ["Age", "male"]
    rows = []

    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)].reset_index(drop=True)
        y = sub["group"].to_numpy()
        variants = {
            "age+sex only": (
                sub[cov_cols].to_numpy(),
                make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
            ),
            "EEG only": (sub[eeg_cols].to_numpy(), build_models()["logreg"]),
            "EEG + age + sex": (sub[eeg_cols + cov_cols].to_numpy(), adjusted_model(len(eeg_cols))),
        }
        for name, (X, model) in variants.items():
            res = evaluate(model, X, y)
            rows.append({"task": task, "analysis": name, "n_subjects": len(sub),
                         "bal_acc": res["balanced_accuracy"][0],
                         "bal_acc_std": res["balanced_accuracy"][1]})
            print(f"{task:18s} {name:18s} bal.acc {res['balanced_accuracy'][0]:.2f}")

        mean, std, n = sex_balanced_eval(sub, eeg_cols, groups)
        rows.append({"task": task, "analysis": "EEG only, sex-balanced subsamples",
                     "n_subjects": n, "bal_acc": mean, "bal_acc_std": std})
        print(f"{task:18s} {'sex-balanced EEG':18s} bal.acc {mean:.2f} ± {std:.2f} (n = {n})")

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "adjusted_results.csv", index=False)


if __name__ == "__main__":
    main()