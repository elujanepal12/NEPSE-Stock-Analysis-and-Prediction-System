from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ml.features.build import build_dataset, FEATURES
from ml.evaluation.walk_forward import date_walk_forward

TARGET = "y_next_ret"

df = pd.read_csv("data/clean_prices.csv", parse_dates=["date"])

# 30 most liquid symbols with (almost) the full history
stats = df.groupby("symbol").agg(rows=("close", "size"), trades=("total_trades", "median"))
symbols = stats[stats.rows >= 150].sort_values("trades", ascending=False).head(30).index
data = build_dataset(df, symbols).dropna(subset=[TARGET])
print(f"{len(symbols)} symbols, {len(data)} usable rows, "
      f"{data.date.nunique()} dates ({data.date.min().date()} to {data.date.max().date()})")

models = {
    "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
}

folds = list(date_walk_forward(data["date"], initial_days=60, test_days=10, gap=1))
records = []
majority_dir_hits = []

for train_dates, test_dates in folds:
    tr = data[data.date.isin(train_dates)]
    te = data[data.date.isin(test_dates)]
    y = te[TARGET].values
    y_dir = te["y_next_dir"].values

    # Baseline: naive forecast (previous close => return 0); direction = repeat last move
    preds = {"Naive (return=0)": np.zeros(len(te))}
    for name, make in models.items():
        m = make().fit(tr[FEATURES], tr[TARGET])
        preds[name] = m.predict(te[FEATURES])

    for name, p in preds.items():
        if name == "Naive (return=0)":
            dir_hat = (te["ret_1"].values > 0).astype(int)
        else:
            dir_hat = (p > 0).astype(int)
        records.append(pd.DataFrame({
            "model": name, "abs_err": np.abs(y - p), "sq_err": (y - p) ** 2,
            "dir_ok": (dir_hat == y_dir).astype(int)}))

    # Baseline: majority direction in the training window
    majority_dir = int(tr["y_next_dir"].mean() > 0.5)
    majority_dir_hits.append((y_dir == majority_dir).astype(int))

res = pd.concat(records)
summary = res.groupby("model").agg(
    MAE=("abs_err", "mean"),
    RMSE=("sq_err", lambda s: np.sqrt(s.mean())),
    directional_accuracy=("dir_ok", "mean"),
    n_test=("abs_err", "size"),
)
hits = np.concatenate(majority_dir_hits)
summary.loc["Majority direction (train window)"] = [np.nan, np.nan, hits.mean(), len(hits)]
summary = summary.sort_values("MAE")

print("\nNext-session return, pooled walk-forward results:")
print(summary.round(5))

test_rows = data[data.date.isin(np.concatenate([t for _, t in folds]))]
print("\nShare of 'up' sessions in test rows:", round(float(test_rows["y_next_dir"].mean()), 3))
print("Share of zero-return sessions in test rows:",
      round(float((test_rows[TARGET] == 0).mean()), 3))

Path("results").mkdir(exist_ok=True)
summary.round(6).to_csv("results/next_return_summary.csv")