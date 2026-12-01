"""Feature definitions and preprocessing shared by training, prediction and the app.

Keeping these in one place means the notebook, `train.py`, `predict.py` and
`app.py` all transform data in exactly the same way.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Exited"

# Identifier columns carry no predictive signal (and Surname is personal data),
# so they are dropped before modelling.
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

RAW_NUMERIC = [
    "CreditScore", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
CATEGORICAL = ["Geography", "Gender"]
ENGINEERED = ["ZeroBalance", "BalanceToSalary", "ProductsPerTenureYear", "AgeOver45"]
NUMERIC = RAW_NUMERIC + ENGINEERED

INPUT_COLUMNS = RAW_NUMERIC + CATEGORICAL


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Uses only the row's own values, so it cannot
    leak information from the test set."""
    out = df.copy()
    out["ZeroBalance"] = (out["Balance"] == 0).astype(int)
    out["BalanceToSalary"] = out["Balance"] / out["EstimatedSalary"].clip(lower=1000)
    out["ProductsPerTenureYear"] = out["NumOfProducts"] / (out["Tenure"] + 1)
    out["AgeOver45"] = (out["Age"] > 45).astype(int)
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifiers/target and return model-ready input columns."""
    X = df.drop(columns=[c for c in ID_COLUMNS + [TARGET] if c in df.columns])
    X = add_features(X)
    return X[NUMERIC + CATEGORICAL]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ]
    )


PRETTY_NAMES = {
    "num__CreditScore": "Credit score",
    "num__Age": "Age",
    "num__Tenure": "Tenure (years)",
    "num__Balance": "Account balance",
    "num__NumOfProducts": "Number of products",
    "num__HasCrCard": "Has credit card",
    "num__IsActiveMember": "Active member",
    "num__EstimatedSalary": "Estimated salary",
    "num__ZeroBalance": "Zero balance",
    "num__BalanceToSalary": "Balance-to-salary ratio",
    "num__ProductsPerTenureYear": "Products per tenure year",
    "num__AgeOver45": "Age over 45",
    "cat__Geography_France": "Country: France",
    "cat__Geography_Germany": "Country: Germany",
    "cat__Geography_Spain": "Country: Spain",
    "cat__Gender_Male": "Gender: Male",
}


def pretty(names) -> list[str]:
    return [PRETTY_NAMES.get(n, n) for n in names]
