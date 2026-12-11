from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.features.build import build_dataset, FEATURES
from ml.evaluation.walk_forward import date_walk_forward

HORIZONS = (5, 10, 15)
LABELS = {0: "down", 1: "sideways", 2: "up"}

df = pd.read_csv("data/clean_prices.csv", parse_dates=["date"])
stats = df.groupby("symbol").agg(rows=("close", "size"), trades=("total_trades", "median"))
symbols = stats[stats.rows >= 150].sort_values("trades", ascending=False).head(30).index
data = build_dataset(df, symbols)

models = {
    "Logistic Regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    "XGBoost": lambda: XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
}

Path("results").mkdir(exist_ok=True)

for h in HORIZONS:
    target = f"y_trend_{h}"
    d = data.dropna(subset=[target]).copy()
    d[target] = d[target].astype(int)
    store = {name: ([], []) for name in list(models) + ["Majority class (baseline)"]}

    # gap = h so training labels never overlap the test window
    for train_dates, test_dates in date_walk_forward(d["date"], initial_days=60, test_days=10, gap=h):
        tr = d[d.date.isin(train_dates)]
        te = d[d.date.isin(test_dates)]
        y_te = te[target].values

        majority = tr[target].mode()[0]
        store["Majority class (baseline)"][0].extend(y_te)
        store["Majority class (baseline)"][1].extend([majority] * len(te))

        classes = np.sort(tr[target].unique())          # XGBoost needs labels 0..K-1
        for name, make in models.items():
            m = make()
            if name == "XGBoost":
                m.fit(tr[FEATURES], np.searchsorted(classes, tr[target]))
                pred = classes[m.predict(te[FEATURES])]
            else:
                m.fit(tr[FEATURES], tr[target])
                pred = m.predict(te[FEATURES])
            store[name][0].extend(y_te)
            store[name][1].extend(pred)

    rows = []
    for name, (yt, yp) in store.items():
        rows.append({"model": name,
                     "accuracy": accuracy_score(yt, yp),
                     "macro_F1": f1_score(yt, yp, average="macro", zero_division=0),
                     "n_test": len(yt)})
    table = pd.DataFrame(rows).set_index("model").sort_values("macro_F1", ascending=False)
    print(f"\n=== {h}-session trend ===")
    print(table.round(3))
    table.round(4).to_csv(f"results/trend_{h}_summary.csv")

    best = table.index[0]
    yt, yp = store[best]
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    print(f"Confusion matrix for {best} (rows = actual, cols = predicted; down/sideways/up):")
    print(cm)
    print("Actual class shares in test rows:",
          pd.Series(yt).value_counts(normalize=True).sort_index().round(3)
          .rename(LABELS).to_dict())