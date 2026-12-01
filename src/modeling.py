"""Model building, evaluation, explainability and business outputs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve, accuracy_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .features import make_preprocessor, pretty

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Chart styling: one accent hue per series, recessive axes and grid.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK_2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.axisbelow": True, "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
})


def build_models(pos_weight: float) -> dict[str, Pipeline]:
    """Candidate models. Every one is a Pipeline, so scaling/encoding is fitted
    inside each CV fold only - no information leaks from validation folds."""
    return {
        "Baseline (always 'stays')": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic regression": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]),
        "Random forest": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEED)),
        ]),
        "XGBoost": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                scale_pos_weight=pos_weight, eval_metric="logloss",
                n_jobs=-1, random_state=SEED)),
        ]),
    }


def compare_cv(models: dict, X, y) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=CV, scoring=["roc_auc", "average_precision", "recall", "accuracy"])
        rows.append({
            "Model": name,
            "ROC-AUC": s["test_roc_auc"].mean(),
            "PR-AUC": s["test_average_precision"].mean(),
            "Recall @0.5": s["test_recall"].mean(),
            "Accuracy": s["test_accuracy"].mean(),
        })
    return pd.DataFrame(rows).set_index("Model").round(3)


def tune_xgb(X, y, pos_weight: float, n_iter: int = 40) -> RandomizedSearchCV:
    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED)),
    ])
    space = {
        "clf__n_estimators": randint(150, 700),
        "clf__learning_rate": loguniform(0.01, 0.2),
        "clf__max_depth": randint(2, 7),
        "clf__min_child_weight": randint(1, 10),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__reg_lambda": loguniform(0.1, 10),
        "clf__scale_pos_weight": [1.0, np.sqrt(pos_weight), pos_weight],
    }
    search = RandomizedSearchCV(
        pipe, space, n_iter=n_iter, scoring="average_precision", cv=CV,
        random_state=SEED, n_jobs=-1, refit=True,
    )
    return search.fit(X, y)


def choose_threshold(model, X, y) -> tuple[float, np.ndarray]:
    """Pick the decision threshold that maximises F1 on OUT-OF-FOLD training
    predictions, so the test set is never used to make this choice."""
    oof = cross_val_predict(model, X, y, cv=CV, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)]), oof


def test_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(threshold, 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 3),
        "pr_auc": round(average_precision_score(y_true, proba), 3),
        "precision": round(precision_score(y_true, pred), 3),
        "recall": round(recall_score(y_true, pred), 3),
        "f1": round(f1_score(y_true, pred), 3),
        "accuracy": round(accuracy_score(y_true, pred), 3),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# ---------------------------------------------------------------- charts
def plot_roc_pr(curves: dict, y_true, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = [ORANGE, BLUE]
    for (name, proba), c in zip(curves.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, proba)
        p, r, _ = precision_recall_curve(y_true, proba)
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {roc_auc_score(y_true, proba):.3f})")
        axes[1].plot(r, p, color=c, label=f"{name} (AP {average_precision_score(y_true, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#cccccc", lw=1)
    axes[1].axhline(y_true.mean(), ls="--", color="#cccccc", lw=1)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(m: dict, path):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = [["Correctly left alone", "False alarm"], ["Missed churner", "Caught churner"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=10)
    ax.set_xticks([0, 1], ["Predicted: stays", "Predicted: leaves"])
    ax.set_yticks([0, 1], ["Actual: stayed", "Actual: left"])
    ax.set_title(f"Confusion matrix (threshold {m['threshold']:.2f})")
    fig.savefig(path)
    plt.close(fig)


def gains_table(y_true, proba) -> pd.DataFrame:
    order = np.argsort(-proba)
    y_sorted = np.asarray(y_true)[order]
    n, total = len(y_sorted), y_sorted.sum()
    rows = []
    for pct in [5, 10, 20, 30, 40, 50]:
        k = int(round(n * pct / 100))
        caught = y_sorted[:k].sum()
        rows.append({"Contact top %": pct, "Customers contacted": k,
                     "Churners caught": int(caught),
                     "% of all churners caught": round(100 * caught / total, 1),
                     "Random calling would catch %": pct,
                     "Lift vs random": round((caught / total) / (pct / 100), 2)})
    return pd.DataFrame(rows)


def plot_gains(y_true, proba, path):
    order = np.argsort(-proba)
    y_sorted = np.asarray(y_true)[order]
    x = np.arange(1, len(y_sorted) + 1) / len(y_sorted) * 100
    captured = np.cumsum(y_sorted) / y_sorted.sum() * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(x, captured, color=BLUE, label="Ranked by model")
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1.5, label="Random calling")
    k = int(len(x) * 0.2)
    ax.scatter([20], [captured[k - 1]], color=BLUE, s=40, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"Top 20% contacted\n→ {captured[k-1]:.0f}% of churners caught",
                xy=(20, captured[k - 1]), xytext=(32, captured[k - 1] - 22),
                color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
    ax.set(xlim=(0, 100), ylim=(0, 102), xlabel="% of customers contacted (highest risk first)",
           ylabel="% of churners reached", title="Cumulative gains: who to call first")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- SHAP
def shap_values(pipeline: Pipeline, X: pd.DataFrame):
    import shap
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    Xt = prep.transform(X)
    names = pretty(prep.get_feature_names_out())
    explainer = shap.TreeExplainer(clf)
    sv = explainer(pd.DataFrame(Xt, columns=names))
    return sv, explainer


def plot_shap_importance(sv, path, top: int = 12):
    imp = pd.Series(np.abs(sv.values).mean(0), index=sv.feature_names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(title="What drives churn risk (mean |SHAP value|)", xlabel="Average impact on churn log-odds")
    fig.savefig(path)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def plot_shap_beeswarm(sv, path):
    import shap
    plt.figure(figsize=(7, 5))
    shap.plots.beeswarm(sv, max_display=12, show=False)
    plt.title("How each feature pushes risk up or down", color=INK, fontweight="bold")
    plt.savefig(path)
    plt.close("all")


# ---------------------------------------------------------------- business
def retention_list(df_test: pd.DataFrame, proba: np.ndarray, top_pct: float = 10) -> pd.DataFrame:
    """Rank customers by expected balance at risk = P(churn) x balance.
    Customers with zero balance are still ranked by probability as a tie-breaker."""
    out = df_test[["CustomerId", "Geography", "Age", "Tenure", "Balance",
                   "NumOfProducts", "IsActiveMember"]].copy()
    out["ChurnProbability"] = proba.round(3)
    out["ExpectedBalanceAtRisk"] = (proba * df_test["Balance"]).round(0)
    out = out.sort_values(["ExpectedBalanceAtRisk", "ChurnProbability"], ascending=False)
    k = int(round(len(out) * top_pct / 100))
    return out.head(k).reset_index(drop=True)


def retention_scenario(df_test, y_true, proba, top_pct=20, save_rate=0.30,
                       margin=0.02, cost_per_contact=10.0) -> dict:
    """Illustrative ROI of a retention campaign.

    ASSUMPTIONS (stated, not measured): a retention offer keeps `save_rate` of the
    churners it reaches; each retained customer is worth `margin` x balance per
    year in net interest margin; each contact costs `cost_per_contact`.
    """
    n = len(proba)
    k = int(round(n * top_pct / 100))
    y = np.asarray(y_true)
    bal = df_test["Balance"].to_numpy()

    def run(idx):
        churners = y[idx] == 1
        saved_value = save_rate * margin * bal[idx][churners].sum()
        cost = cost_per_contact * len(idx)
        return int(churners.sum()), saved_value, cost

    model_idx = np.argsort(-(proba * np.maximum(bal, 1)))[:k]
    rng = np.random.default_rng(SEED)
    rand_idx = rng.choice(n, size=k, replace=False)
    m_c, m_v, m_cost = run(model_idx)
    r_c, r_v, r_cost = run(rand_idx)
    return {
        "customers_contacted": k,
        "assumptions": {"save_rate": save_rate, "annual_margin_on_balance": margin,
                        "cost_per_contact": cost_per_contact},
        "model": {"churners_reached": m_c, "annual_value_retained": round(m_v),
                  "campaign_cost": round(m_cost), "net_value": round(m_v - m_cost)},
        "random": {"churners_reached": r_c, "annual_value_retained": round(r_v),
                   "campaign_cost": round(r_cost), "net_value": round(r_v - r_cost)},
    }
