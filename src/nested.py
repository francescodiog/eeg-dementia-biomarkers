"""Nested cross-validation: hyperparameters are tuned inside each training fold."""
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARAM_GRID = {
    "selectkbest__k": [5, 10, 20, 40],
    "logisticregression__C": [0.05, 0.2, 1.0],
}


def nested_evaluate(X, y, n_repeats=5, n_splits=5) -> dict:
    multiclass = len(np.unique(y)) > 2
    scoring = {
        "balanced_accuracy": "balanced_accuracy",
        "auc": "roc_auc_ovr" if multiclass else "roc_auc",
    }
    pipe = make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif),
        LogisticRegression(class_weight="balanced", max_iter=5000),
    )
    stats = {k: [] for k in scoring}
    for r in range(n_repeats):
        inner = StratifiedKFold(n_splits, shuffle=True, random_state=r)
        outer = StratifiedKFold(n_splits, shuffle=True, random_state=100 + r)
        search = GridSearchCV(pipe, PARAM_GRID, cv=inner,
                              scoring="balanced_accuracy", n_jobs=-1)
        res = cross_validate(search, X, y, cv=outer, scoring=scoring)
        for k in scoring:
            stats[k].append(res[f"test_{k}"].mean())
    return {k: (np.mean(v), np.std(v)) for k, v in stats.items()}