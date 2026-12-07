"""Check whether age and sex alone separate the groups (potential confounds)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RESULTS, load_participants
from src.evaluation import evaluate
from src.experiments import TASKS


def main():
    df = load_participants()
    print(df["Gender"].value_counts(), "\n")
    df["male"] = df["Gender"].astype(str).str.upper().str.startswith("M").astype(int)
    print(pd.crosstab(df["group"], df["male"], normalize="index").round(2), "\n")

    rows = []
    for task, groups in TASKS.items():
        sub = df[df["group"].isin(groups)]
        y = sub["group"].to_numpy()
        res = {"task": task}

        for label, cols in {"age": ["Age"], "age+sex": ["Age", "male"]}.items():
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(class_weight="balanced"))
            out = evaluate(model, sub[cols].to_numpy(), y)
            res[f"{label}_bal_acc"] = out["balanced_accuracy"][0]

        if len(groups) == 2:
            a, b = (sub[sub["group"] == g] for g in groups)
            res["age_p"] = mannwhitneyu(a["Age"], b["Age"]).pvalue
            res["sex_p"] = chi2_contingency(pd.crosstab(sub["group"], sub["male"]))[1]

        rows.append(res)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "confound_check.csv", index=False)


if __name__ == "__main__":
    main()