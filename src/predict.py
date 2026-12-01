"""Score new customers with the saved model.

Usage (from the project root):
    python -m src.predict path/to/customers.csv [output.csv]

The input CSV needs the same columns as the training data
(CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts,
HasCrCard, IsActiveMember, EstimatedSalary). ID columns are kept if present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

from .features import INPUT_COLUMNS, prepare

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"


def load_model(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def score(df: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    bundle = bundle or load_model()
    missing = set(INPUT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    proba = bundle["pipeline"].predict_proba(prepare(df))[:, 1]
    out = df.copy()
    out["ChurnProbability"] = proba.round(4)
    out["PredictedToLeave"] = (proba >= bundle["threshold"]).astype(int)
    out["RiskBand"] = pd.cut(proba, [0, 0.2, 0.4, 0.6, 1.0], include_lowest=True,
                             labels=["Low", "Medium", "High", "Very high"])
    return out.sort_values("ChurnProbability", ascending=False)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_scored.csv")
    result = score(pd.read_csv(src))
    result.to_csv(dst, index=False)
    print(f"Scored {len(result):,} customers -> {dst}")
    print(result["RiskBand"].value_counts().sort_index().to_string())
