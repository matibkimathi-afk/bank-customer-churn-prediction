"""Train, evaluate and save the churn model.

Run from the project root:
    python -m src.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from .features import TARGET, prepare
from . import modeling as M

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Churn_Modelling.csv"
FIG = ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"


def main(n_iter: int = 40) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not DATA.exists():
        raise SystemExit("Data not found. Run `python scripts/download_data.py` first.")
    df = pd.read_csv(DATA)

    # 1. Hold out a test set FIRST. It is touched exactly once, at the end.
    df_train, df_test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=M.SEED)
    X_train, y_train = prepare(df_train), df_train[TARGET]
    X_test, y_test = prepare(df_test), df_test[TARGET]
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Train {len(X_train):,} | Test {len(X_test):,} | churn rate {y_train.mean():.1%}")

    # 2. Compare candidate models with 5-fold CV on the training set only.
    models = M.build_models(pos_weight)
    cv_table = M.compare_cv(models, X_train, y_train)
    print("\nCross-validated comparison (training set):\n", cv_table)

    # 3. Tune XGBoost (optimising PR-AUC, which suits an imbalanced target).
    search = M.tune_xgb(X_train, y_train, pos_weight, n_iter=n_iter)
    best = search.best_estimator_
    print(f"\nTuned XGBoost CV PR-AUC: {search.best_score_:.3f}")

    # 4. Choose the decision threshold from out-of-fold training predictions.
    threshold, _ = M.choose_threshold(best, X_train, y_train)
    print(f"Chosen threshold (max F1, out-of-fold): {threshold:.3f}")

    # 5. Final evaluation on the untouched test set.
    lr = models["Logistic regression"].fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    proba_lr = lr.predict_proba(X_test)[:, 1]
    metrics = {
        "tuned_xgboost": M.test_metrics(y_test, proba, threshold),
        "tuned_xgboost_at_0.5": M.test_metrics(y_test, proba, 0.5),
        "logistic_regression_at_0.5": M.test_metrics(y_test, proba_lr, 0.5),
        "majority_class_baseline_accuracy": round(1 - y_test.mean(), 3),
    }
    print("\nTest set:", json.dumps(metrics["tuned_xgboost"], indent=2))

    # 6. Charts.
    M.plot_roc_pr({"Logistic regression": proba_lr, "Tuned XGBoost": proba},
                  y_test, FIG / "roc_pr_curves.png")
    M.plot_confusion(metrics["tuned_xgboost"], FIG / "confusion_matrix.png")
    M.plot_gains(y_test, proba, FIG / "cumulative_gains.png")

    # 7. Explainability.
    sv, _ = M.shap_values(best, X_test)
    top_drivers = M.plot_shap_importance(sv, FIG / "shap_importance.png")
    M.plot_shap_beeswarm(sv, FIG / "shap_beeswarm.png")

    # 8. Business outputs.
    gains = M.gains_table(y_test, proba)
    retention = M.retention_list(df_test, proba, top_pct=10)
    retention.to_csv(ROOT / "reports" / "retention_list_top10pct.csv", index=False)
    scenario = M.retention_scenario(df_test, y_test, proba)

    # 9. Save everything the app and predict.py need.
    joblib.dump({"pipeline": best, "threshold": threshold,
                 "best_params": search.best_params_}, MODEL_PATH)
    summary = {
        "cv_comparison": cv_table.reset_index().to_dict(orient="records"),
        "tuned_xgboost_cv_pr_auc": round(search.best_score_, 3),
        "best_params": {k: (float(v) if hasattr(v, "__float__") else v) for k, v in search.best_params_.items()},
        "test_metrics": metrics,
        "gains": gains.to_dict(orient="records"),
        "top_drivers": top_drivers.round(3).to_dict(),
        "retention_scenario": scenario,
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved model to {MODEL_PATH.relative_to(ROOT)} and reports/metrics.json")
    return summary


if __name__ == "__main__":
    main()
