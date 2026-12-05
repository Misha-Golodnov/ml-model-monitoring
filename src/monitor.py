import time
from pathlib import Path

import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from prometheus_client import start_http_server, Gauge

BASE_DIR = Path(__file__).resolve().parent.parent

model = CatBoostClassifier()
model.load_model(str(BASE_DIR / "models/catboost.cbm"))

current = pd.read_csv(BASE_DIR / "data/current.csv")
hours_drift = pd.read_csv(BASE_DIR / "data/hours_drift.csv")

f1_metric = Gauge(
    "ml_model_f1_score",
    "Current model F1 score",
)


def calculate_f1(data:pd.DataFrame) -> float:
    X = data.drop(columns=["class"])
    y_true = data["class"]

    y_pred = model.predict(X).ravel()

    return f1_score(y_true, y_pred)

def main():
    started_at = time.monotonic()
    start_http_server(8000)

    print("Monitoring started on port 8000")

    while True:
        elapsed_time = time.monotonic() - started_at

        if elapsed_time < 60:
            data = current
            mode = "Normal"
        else:
            data = hours_drift
            mode = "Drift"

        f1 = calculate_f1(data)
        f1_metric.set(f1)

        print(f"Mode: {mode}, F1: {f1}")

        time.sleep(5)

if __name__ == "__main__":
    main()
