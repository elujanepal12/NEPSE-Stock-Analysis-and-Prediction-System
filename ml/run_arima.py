import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from ml.features.build import build_dataset
from ml.evaluation.walk_forward import date_walk_forward

warnings.filterwarnings("ignore")

df = pd.read_csv("data/clean_prices.csv", parse_dates=["date"])
stats = df.groupby("symbol").agg(rows=("close", "size"), trades=("total_trades", "median"))
symbols = list(stats[stats.rows >= 150].sort_values("trades", ascending=False).head(10).index)

data = build_dataset(df, symbols).dropna(subset=["y_next_ret"])
rets = {s: df[df.symbol == s].sort_values("date").set_index("date")["close"].pct_change().dropna()
        for s in symbols}

records = []
for train_dates, test_dates in date_walk_forward(data["date"], initial_days=60, test_days=10, gap=1):
    last_train = train_dates.max()
    for s in symbols:
        r = rets[s]
        train_r = r[r.index <= last_train]
        te = data[(data.symbol == s) & (data.date.isin(test_dates))]
        if len(train_r) < 40 or te.empty:
            continue
        try:
            fit = ARIMA(train_r.values, order=(1, 0, 1)).fit()
        except Exception:
            continue

        # Extend one session past the last test date so each test date t has a forecast for t+1.
        # Parameters stay fixed from training (refit=False), so no test information leaks in.
        end_pos = r.index.get_loc(te["date"].max()) + 1
        ext = r.iloc[: end_pos + 1]
        fitted = fit.apply(ext.values, refit=False).fittedvalues   # fitted[i] predicts ext[i] from data before i

        for _, row in te.iterrows():
            pos = r.index.get_loc(row["date"])
            arima_pred = fitted[pos + 1]
            y = row["y_next_ret"]
            for name, p, d_hat in [
                ("Naive (return=0)", 0.0, int(row["ret_1"] > 0)),
                ("ARIMA(1,0,1)", arima_pred, int(arima_pred > 0)),
            ]:
                records.append({"model": name, "abs_err": abs(y - p), "sq_err": (y - p) ** 2,
                                "dir_ok": int(d_hat == row["y_next_dir"])})

res = pd.DataFrame(records)
summary = res.groupby("model").agg(
    MAE=("abs_err", "mean"),
    RMSE=("sq_err", lambda s: np.sqrt(s.mean())),
    directional_accuracy=("dir_ok", "mean"),
    n_test=("abs_err", "size"),
)
print(f"{len(symbols)} symbols: {', '.join(symbols)}")
print(summary.round(5))

Path("results").mkdir(exist_ok=True)
summary.round(6).to_csv("results/arima_vs_naive_summary.csv")