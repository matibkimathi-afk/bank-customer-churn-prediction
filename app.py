"""Streamlit app: predict whether a bank customer will leave, and explain why.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.features import pretty, prepare
from src.predict import load_model, score

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def get_model():
    bundle = load_model()
    pipe = bundle["pipeline"]
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    names = pretty(pipe.named_steps["prep"].get_feature_names_out())
    return bundle, explainer, names


@st.cache_data
def get_metrics():
    p = ROOT / "reports" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


bundle, explainer, feature_names = get_model()
pipe, threshold = bundle["pipeline"], bundle["threshold"]

st.title("🏦 Bank Customer Churn Predictor")
st.caption("Estimates how likely a customer is to close their account, and shows which factors drive that risk. "
           "Trained on a public dataset of 10,000 bank customers.")

tab_single, tab_batch, tab_about = st.tabs(["Score one customer", "Score a CSV file", "About the model"])

# ------------------------------------------------------------------ single
with tab_single:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Customer details")
        geography = st.selectbox("Country", ["France", "Germany", "Spain"])
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        age = st.slider("Age", 18, 92, 42)
        tenure = st.slider("Tenure (years with the bank)", 0, 10, 3)
        balance = st.number_input("Account balance", 0.0, 300000.0, 95000.0, step=1000.0)
        salary = st.number_input("Estimated annual salary", 0.0, 250000.0, 100000.0, step=1000.0)
        credit = st.slider("Credit score", 350, 850, 650)
        products = st.select_slider("Number of products held", [1, 2, 3, 4], value=1)
        has_card = st.checkbox("Has a credit card", value=True)
        active = st.checkbox("Active member", value=False)

    row = pd.DataFrame([{
        "CreditScore": credit, "Geography": geography, "Gender": gender, "Age": age,
        "Tenure": tenure, "Balance": balance, "NumOfProducts": products,
        "HasCrCard": int(has_card), "IsActiveMember": int(active), "EstimatedSalary": salary,
    }])
    result = score(row, bundle).iloc[0]
    p = float(result["ChurnProbability"])

    with right:
        st.subheader("Prediction")
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{p:.0%}")
        c2.metric("Risk band", str(result["RiskBand"]))
        c3.metric("Flag for retention call?", "Yes" if p >= threshold else "No",
                  help=f"Flagged when probability ≥ {threshold:.2f} (threshold chosen to balance precision and recall).")

        st.subheader("Why this prediction?")
        Xt = pipe.named_steps["prep"].transform(prepare(row))
        raw = prepare(row).iloc[0]

        def label(name):
            """Describe a feature using this customer's own value."""
            if name == "Gender: Male":
                return f"Gender: {gender}"
            if name.startswith("Country: "):
                c = name.split(": ")[1]
                return f"Country: {c}" if c == geography else f"Not in {c}"
            flags = {"Active member": (active, "Inactive member"),
                     "Has credit card": (has_card, "No credit card"),
                     "Zero balance": (balance == 0, "Has a balance"),
                     "Age over 45": (age > 45, "Age 45 or under")}
            if name in flags:
                is_true, otherwise = flags[name]
                return name if is_true else otherwise
            return name

        contrib = pd.Series(explainer(Xt).values[0], index=[label(n) for n in feature_names])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        colors = ["#f47230" if v > 0 else "#257de0" for v in top.values]
        ax.barh(top.index, top.values, color=colors, height=0.6)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_xlabel("Effect on churn risk (← lowers  |  raises →)")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        st.pyplot(fig)
        raises = [n for n, v in contrib.sort_values(ascending=False).items() if v > 0][:3]
        lowers = [n for n, v in contrib.sort_values().items() if v < 0][:3]
        st.markdown(f"**Raising risk:** {', '.join(raises) or '—'}  \n**Lowering risk:** {', '.join(lowers) or '—'}")
        st.info("Orange bars push this customer towards leaving; blue bars keep them. "
                "Values are SHAP contributions from the tuned XGBoost model.")

# ------------------------------------------------------------------ batch
with tab_batch:
    st.subheader("Score many customers at once")
    st.write("Upload a CSV with the columns: CreditScore, Geography, Gender, Age, Tenure, Balance, "
             "NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary. You get back a list ranked by risk.")
    up = st.file_uploader("Customer CSV", type="csv")
    if up is not None:
        try:
            scored = score(pd.read_csv(up), bundle)
            scored["ExpectedBalanceAtRisk"] = (scored["ChurnProbability"] * scored["Balance"]).round(0)
            st.write(f"{len(scored):,} customers scored · {int(scored['PredictedToLeave'].sum()):,} flagged")
            st.dataframe(scored.drop(columns=["Surname"], errors="ignore"))
            st.download_button("Download ranked list", scored.to_csv(index=False), "scored_customers.csv", "text/csv")
        except ValueError as e:
            st.error(str(e))

# ------------------------------------------------------------------ about
with tab_about:
    m = get_metrics()
    if m:
        t = m["test_metrics"]["tuned_xgboost"]
        st.subheader("Performance on 2,000 held-out customers")
        c = st.columns(4)
        c[0].metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        c[1].metric("PR-AUC", f"{t['pr_auc']:.3f}", help="Random guessing scores about 0.20 here.")
        c[2].metric("Recall", f"{t['recall']:.0%}", help="Share of actual leavers the model flags.")
        c[3].metric("Precision", f"{t['precision']:.0%}", help="Share of flagged customers who really leave.")
        g20 = next(g for g in m["gains"] if g["Contact top %"] == 20)
        st.write(f"Calling the riskiest **20%** of customers reaches **{g20['% of all churners caught']:.0f}%** "
                 f"of all churners — **{g20['Lift vs random']}×** what random calling would.")
        fig_dir = ROOT / "reports" / "figures"
        a, b = st.columns(2)
        a.image(str(fig_dir / "cumulative_gains.png"))
        b.image(str(fig_dir / "shap_importance.png"))
    st.caption("Built by Benson Kimathi · Python, scikit-learn, XGBoost, SHAP, Streamlit. "
               "Public dataset; no real customer data used.")
