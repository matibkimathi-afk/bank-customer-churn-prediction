# Bank Customer Churn Prediction

**Which bank customers are about to leave, and who should the retention team call first?**

An end-to-end machine learning project. It predicts which customers will close their accounts, explains why, and turns the predictions into a ranked call list. It also ships as an interactive Streamlit app.

**[▶ Try the live app](https://kimathi-bank-churn.streamlit.app/)**

![Cumulative gains](reports/figures/cumulative_gains.png)

## Key results

Results are on 2,000 customers the model never saw during training or tuning.

| | Tuned XGBoost | Logistic regression | Always predict "stays" |
|---|---|---|---|
| ROC-AUC | **0.870** | 0.776 | 0.500 |
| PR-AUC | **0.723** | 0.504 | 0.204 |
| Recall (churners caught) | **72%** | 67% | 0% |
| Precision (flagged customers who really leave) | **57%** | 39% | – |

- **The top 20% of customers by model risk include 63% of all churners.** That is about **3× more** than calling the same number of customers at random.
- The top 10% alone include **42%** of churners.
- **The main drivers are number of products, age and inactivity.** Inactivity is the one a bank can act on directly.
- Always predicting "stays" would score **79.6% accuracy** while catching zero churners. That's why this project uses ROC-AUC, PR-AUC, precision and recall to judge models.

## Business question

A retention team has a limited number of calls each month. If those calls go to customers who are actually about to leave, and who hold meaningful balances, the same effort keeps far more business. This project:

1. finds the customers most likely to leave,
2. explains each prediction, so the conversation with the customer can be targeted,
3. ranks customers by **expected balance at risk = churn probability × balance**,
4. estimates the value of a model-ranked campaign compared with a random one, under clearly stated assumptions.

## What drives churn

![Churn rate by key features](reports/figures/eda_churn_rates.png)

| Finding | Evidence |
|---|---|
| Customers with **2 products** rarely leave (8%). With **1 product**, 28% leave; with **3–4**, 83–100% leave. | EDA + SHAP (top driver) |
| Churn rises sharply with **age** and peaks at **51–60 (56%)** | EDA + SHAP (2nd driver) |
| **Inactive members** churn about twice as often as active ones (27% vs 14%) | EDA + SHAP (3rd driver) |
| Customers in **Germany** churn about twice as often as those in France or Spain | EDA |

![SHAP feature importance](reports/figures/shap_importance.png)

## Approach

| Step | What I did | Why |
|---|---|---|
| Data checks | No missing values or duplicate customers; 20.4% churn rate | Confirms the data is usable and shows the class imbalance |
| Leakage control | Held out a stratified 20% test set **before any modelling**. All scaling and encoding sit inside scikit-learn `Pipeline`s, so they are fitted on training folds only | Keeps the test score honest |
| Feature engineering | `ZeroBalance`, `BalanceToSalary`, `ProductsPerTenureYear`, `AgeOver45` | Each uses only the row's own values, so no leakage |
| Model comparison | Majority-class baseline → logistic regression → random forest → XGBoost, with 5-fold stratified CV | Shows the gain at each step |
| Class imbalance | Class weights (`class_weight`, `scale_pos_weight`) | Simpler and safer than resampling |
| Tuning | Randomised search (40 combinations) optimising **PR-AUC** | PR-AUC suits a rare positive class |
| Threshold | Chosen by maximising F1 on **out-of-fold training predictions** (0.40, not the default 0.5) | The test set plays no part in any decision |
| Explainability | SHAP for overall drivers and for each individual prediction | Explains every prediction, both to a business user and to a regulator |

### Cross-validated model comparison (training set)

| Model | ROC-AUC | PR-AUC | Recall @ 0.5 | Accuracy |
|---|---|---|---|---|
| Baseline (always "stays") | 0.500 | 0.204 | 0.000 | 0.796 |
| Logistic regression | 0.769 | 0.501 | 0.667 | 0.719 |
| Random forest | 0.858 | 0.674 | 0.621 | 0.845 |
| XGBoost | 0.861 | 0.695 | 0.730 | 0.808 |
| **XGBoost, tuned** | – | **0.701** | – | – |

Tuning added only a small gain (0.695 → 0.701 PR-AUC). Most of the improvement came from choosing a non-linear model, not from hyperparameters.

![ROC and PR curves](reports/figures/roc_pr_curves.png)

## From predictions to action

`reports/retention_list_top10pct.csv` holds the 200 highest-priority test-set customers, ranked by expected balance at risk.

**Illustrative campaign: 400 calls (the top 20%)**

The figures below rest on *stated assumptions, not measured results*: a retention offer keeps 30% of the churners it reaches, a retained customer is worth 2% of their balance per year, and each call costs 10 (dataset currency units).

| | Model-ranked list | Random list |
|---|---|---|
| Churners reached | 213 | 79 |
| Annual value retained | ~162,000 | ~44,000 |
| Net value after call costs | **~158,000** | ~40,000 |

Ranking by *value* reaches slightly fewer churners (213) than ranking by *probability alone* (257), but the churners it reaches hold more money. Which ranking to use is a business decision.

## The app

`app.py` is a Streamlit app with three tabs:

- **Score one customer.** Enter a customer's details to get a churn probability, a risk band, a call/no-call flag, and a SHAP chart of the factors raising or lowering that customer's risk.
- **Score a CSV file.** Upload a file of customers and download them ranked by risk and balance at risk.
- **About the model.** Shows the test-set performance and key charts.

## Project structure

```
├── app.py                      # Streamlit app
├── notebooks/
│   └── churn_analysis.ipynb    # Full analysis with commentary (start here)
├── src/
│   ├── features.py             # Feature engineering + preprocessing (shared everywhere)
│   ├── modeling.py             # Models, CV, tuning, threshold, SHAP, charts, business outputs
│   ├── train.py                # Reproducible training script
│   └── predict.py              # Score new customers from the command line
├── models/churn_model.joblib   # Trained pipeline + decision threshold
├── reports/
│   ├── figures/                # All charts
│   ├── metrics.json            # All results, machine-readable
│   └── retention_list_top10pct.csv
├── scripts/download_data.py
└── data/README.md              # Data dictionary and source
```

## Run it yourself

```bash
git clone https://github.com/matibkimathi-afk/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python scripts/download_data.py      # get the data
python -m src.train                  # retrain (≈1 min), regenerates model, metrics and charts
streamlit run app.py                 # launch the app
python -m src.predict data/Churn_Modelling.csv   # score a CSV from the command line
```

## Limitations

- **One snapshot from one European bank.** Churn behaviour elsewhere, such as Kenyan retail banking with heavy mobile-money use, could look very different.
- **No time dimension.** The data doesn't show *when* customers left or how their behaviour changed beforehand. Trends such as falling deposits or fewer logins would likely be stronger predictors.
- **Small groups.** Only 326 customers hold 3–4 products, and almost all of them left. The model's view of this group is fragile.
- **Assumed campaign economics.** Save rate, margin and call cost are assumptions. A controlled test would be needed to measure them.
- **Fairness.** Gender and country are model inputs, and gender is a protected characteristic. Before real use, these inputs need a fairness review, or removal followed by a measurement of the impact.

## Next steps

- Add behavioural time-series features (balance trend, transaction frequency, digital activity).
- A/B test retention offers to measure the real save rate.
- Calibrate probabilities, monitor drift monthly and retrain when performance drops.

## Tools

Python · pandas · scikit-learn · XGBoost · SHAP · matplotlib · Streamlit · Jupyter

---

**Benson Mati Kimathi** — Data analyst · BSc Applied Statistics with IT
[GitHub](https://github.com/matibkimathi-afk) · See also: [Kenya mobile money forecast](https://github.com/matibkimathi-afk/kenya-mobile-money-forecast) ([Tableau dashboard](https://public.tableau.com/app/profile/benson.kimathi/viz/KenyaMobileMoney-TrendsandForecast/KenyaMobileMoneyMoreAgentsLessCashCBKdataMar2007-Sep2026forecasttoSep2027))

*Uses a public dataset only. No real or employer customer data was used.*
