"""Permutation test and bootstrap CIs (over subjects) for the logistic regression baseline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, permutation_test_score,
)

from src.data import RESULTS
from src.experiments import TASKS, build_models, load_features

N_PERM = 500
N_BOOT = 2000


def oof_proba(model, X, y, n_repeats=10):
    """Out-of-fold probabilities per subject, averaged over repeated 5-fold splits."""
    probas = [
        cross_val_predict(
            model, X, y, method="predict_proba",
            cv=StratifiedKFold(5, shuffle=True, random_state=r),
        )
        for r in range(n_repeats)
    ]
    return np.mean(probas, axis=0)


def metrics(y, proba, classes):
    pred = classes[proba.argmax(axis=1)]
    if len(classes) == 2:
        auc = roc_auc_score(y, proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovr", labels=classes)
    return balanced_accuracy_score(y, pred), auc


def bootstrap_ci(y, proba, classes, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < len(classes):
            continue
        stats.append(metrics(y[idx], proba[idx], classes))
    return np.percentile(stats, [2.5, 97.5], axis=0)  # rows: low/high, cols: bal.acc/AUC


def main():
    df, feature_cols = load_features()
    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        X, y = sub[feature_cols].to_numpy(), sub["group"].to_numpy()
        classes = np.unique(y)
        model = build_models()["logreg"]

        proba = oof_proba(model, X, y)
        ba, auc = metrics(y, proba, classes)
        (ba_lo, auc_lo), (ba_hi, auc_hi) = bootstrap_ci(y, proba, classes)

        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
        _, _, p_value = permutation_test_score(
            model, X, y, cv=cv, scoring="balanced_accuracy",
            n_permutations=N_PERM, n_jobs=-1, random_state=0,
        )

        rows.append({
            "task": task, "n_subjects": len(sub),
            "bal_acc": ba, "bal_acc_ci_low": ba_lo, "bal_acc_ci_high": ba_hi,
            "auc": auc, "auc_ci_low": auc_lo, "auc_ci_high": auc_hi,
            "perm_p_value": p_value,
        })
        print(f"{task:18s} bal.acc {ba:.2f} [{ba_lo:.2f}, {ba_hi:.2f}]   "
              f"AUC {auc:.2f} [{auc_lo:.2f}, {auc_hi:.2f}]   p = {p_value:.3f}")

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "significance_results.csv", index=False)


if __name__ == "__main__":
    main()