import numpy as np
import pandas as pd
from .indicators import sma, rsi, macd

FEATURES = ["ret_1", "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5",
            "vol_chg", "volatility_10", "sma_ratio_10", "sma_ratio_20",
            "rsi_14", "macd_norm", "macd_hist_norm"]

def build_symbol(g, horizons=(5, 10, 15), k=0.5):
    g = g.sort_values("date").copy()
    c = g["close"]

    # Features: each uses only data up to and including the row's own date
    g["ret_1"] = c.pct_change()
    g["vol_chg"] = np.log1p(g["volume"]).diff()
    g["volatility_10"] = g["ret_1"].rolling(10).std()
    g["sma_ratio_10"] = c / sma(c, 10) - 1
    g["sma_ratio_20"] = c / sma(c, 20) - 1
    g["rsi_14"] = rsi(c, 14)
    line, _, hist = macd(c)
    g["macd_norm"] = line / c
    g["macd_hist_norm"] = hist / c
    for lag in (1, 2, 3, 5):
        g[f"ret_lag_{lag}"] = g["ret_1"].shift(lag)

    # Targets: these look forward on purpose
    g["y_next_ret"] = c.shift(-1) / c - 1
    g["y_next_dir"] = (g["y_next_ret"] > 0).astype(int)
    for h in horizons:
        fut = c.shift(-h) / c - 1
        thr = k * g["volatility_10"] * np.sqrt(h)
        trend = np.select([fut > thr, fut < -thr], [2, 0], default=1).astype(float)
        trend[fut.isna().values] = np.nan
        g[f"y_trend_{h}"] = trend
    return g

def build_dataset(df, symbols):
    parts = [build_symbol(g) for s, g in df[df.symbol.isin(symbols)].groupby("symbol")]
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=FEATURES)