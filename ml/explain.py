from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

from ml.features.build import build_dataset, FEATURES

df = pd.read_csv("data/clean_prices.csv", parse_dates=["date"])
stats = df.groupby("symbol").agg(rows=("close", "size"), trades=("total_trades", "median"))
symbols = stats[stats.rows >= 150].sort_values("trades", ascending=False).head(30).index
data = build_dataset(df, symbols).dropna(subset=["y_next_ret"])

dates = np.array(sorted(data.date.unique()))
cut = dates[int(len(dates) * 0.8)]
tr, te = data[data.date < cut], data[data.date >= cut]

model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                     subsample=0.8, random_state=42).fit(tr[FEATURES], tr["y_next_ret"])

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(te[FEATURES])

imp = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)})
       .sort_values("mean_abs_shap", ascending=False))
print(f"Trained on dates before {cut.date()}, explained {len(te)} later rows")
print(imp.round(6).to_string(index=False))

# One local explanation: the most recent row of the first symbol
row = te[te.symbol == te.symbol.iloc[0]].iloc[[-1]]
contrib = pd.Series(explainer.shap_values(row[FEATURES])[0], index=FEATURES)
print(f"\nLocal explanation for {row.symbol.iloc[0]} on {row.date.iloc[0].date()}:")
print(contrib.sort_values(key=abs, ascending=False).head(5).round(6))

Path("results").mkdir(exist_ok=True)
imp.to_csv("results/shap_importance.csv", index=False)