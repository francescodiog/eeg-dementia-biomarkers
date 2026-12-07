"""Shared definitions for the classification experiments."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RESULTS

TASKS = {
    "AD vs CN": ["AD", "CN"],
    "FTD vs CN": ["FTD", "CN"],
    "AD vs FTD": ["AD", "FTD"],
    "AD vs FTD vs CN": ["AD", "FTD", "CN"],
}


def load_features():
    """Subject-level feature table. Relative powers are log-transformed."""
    df = pd.read_csv(RESULTS / "features.csv")
    feature_cols = [c for c in df.columns if c not in ("participant_id", "group")]
    log_cols = [c for c in feature_cols if c.startswith(("relpow_", "theta_alpha_"))]
    df[log_cols] = np.log10(df[log_cols])
    return df, feature_cols


def build_models():
    return {
        "chance": DummyClassifier(strategy="prior"),
        "logreg": make_pipeline(
            StandardScaler(),
            SelectKBest(f_classif, k=20),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=0
        ),
    }

def load_feature_sets():
    """Merged feature table and the three feature sets compared in the project."""
    spectral, spectral_cols = load_features()
    aperiodic = pd.read_csv(RESULTS / "features_aperiodic.csv")
    aperiodic_cols = [c for c in aperiodic.columns if c not in ("participant_id", "group")]
    df = spectral.merge(aperiodic.drop(columns="group"), on="participant_id")
    sets = {
        "band powers (baseline)": spectral_cols,
        "aperiodic + alpha": aperiodic_cols,
        "combined": spectral_cols + aperiodic_cols,
    }
    return df, sets