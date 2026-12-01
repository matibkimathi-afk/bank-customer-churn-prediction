# Data

`Churn_Modelling.csv` — 10,000 customers of a European retail bank, one row per customer,
with `Exited = 1` for customers who closed their account.

Source: the public "Bank Customer Churn Modelling" dataset on Kaggle
(https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling).

The CSV is not committed. Download it with:

```bash
python scripts/download_data.py
```

| Column | Meaning |
|---|---|
| CreditScore | Credit score (350–850) |
| Geography | France, Germany or Spain |
| Gender | Female / Male |
| Age | Age in years |
| Tenure | Years as a customer (0–10) |
| Balance | Account balance |
| NumOfProducts | Number of bank products held (1–4) |
| HasCrCard | Has a credit card (1/0) |
| IsActiveMember | Active member (1/0) |
| EstimatedSalary | Estimated annual salary |
| Exited | **Target** — left the bank (1/0) |

`RowNumber`, `CustomerId` and `Surname` are identifiers and are not used by the model.
