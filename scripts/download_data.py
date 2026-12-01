"""Download the public Bank Customer Churn dataset (10,000 customers).

Original source: "Bank Customer Churn Modelling" dataset on Kaggle
(https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling).
The CSV is not committed to this repo; this script fetches a public mirror.
If the mirror is unavailable, download Churn_Modelling.csv from Kaggle and
place it in data/.
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "Churn_Modelling.csv"

if __name__ == "__main__":
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST}")
    else:
        urlretrieve(URL, DEST)
        print(f"Downloaded to {DEST}")
