"""Cross-validated evaluation. Each row is one subject, so every split is subject-wise."""
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate


def evaluate(model, X, y, n_splits=5, n_repeats=20, seed=0) -> dict:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    multiclass = len(np.unique(y)) > 2
    scoring = {
        "balanced_accuracy": "balanced_accuracy",
        "auc": "roc_auc_ovr" if multiclass else "roc_auc",
    }
    res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {k: (res[f"test_{k}"].mean(), res[f"test_{k}"].std()) for k in scoring}