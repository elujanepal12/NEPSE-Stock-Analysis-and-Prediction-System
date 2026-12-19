import pandas as pd
from sqlalchemy import select

from ml.features.indicators import macd, rsi, sma

from ..models import HistoricalStockPrice, db

RANGES = {"1m": 22, "3m": 66, "6m": 132, "all": None}


def load_prices(company_id):
    rows = db.session.execute(
        select(HistoricalStockPrice.trading_date, HistoricalStockPrice.open,
               HistoricalStockPrice.high, HistoricalStockPrice.low,
               HistoricalStockPrice.close, HistoricalStockPrice.volume)
        .where(HistoricalStockPrice.company_id == company_id)
        .order_by(HistoricalStockPrice.trading_date)
    ).all()
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    return df


def add_indicators(df):
    df = df.copy()
    df["sma20"] = sma(df["close"], 20)
    df["rsi14"] = rsi(df["close"], 14)
    df["macd"], df["macd_signal"], df["macd_hist"] = macd(df["close"])
    return df


def classify_trend(df, window=20, threshold=0.03):
    """Rule (FR-07): uptrend if the close rose more than 3% over the last 20 sessions and
    sits above its 20-session average; downtrend if it fell more than 3% and sits below it;
    otherwise sideways."""
    if len(df) < window + 1:
        return "not enough data"
    c = df["close"]
    change = c.iloc[-1] / c.iloc[-1 - window] - 1
    above = c.iloc[-1] > sma(c, window).iloc[-1]
    if change > threshold and above:
        return "uptrend"
    if change < -threshold and not above:
        return "downtrend"
    return "sideways"


def _clean(series):
    return [None if pd.isna(v) else float(v) for v in series]


def chart_payload(df):
    return {
        "dates": [d.isoformat() for d in df["date"]],
        "open": _clean(df["open"]), "high": _clean(df["high"]),
        "low": _clean(df["low"]), "close": _clean(df["close"]),
        "volume": _clean(df["volume"]),
        "sma20": _clean(df["sma20"]), "rsi14": _clean(df["rsi14"]),
        "macd": _clean(df["macd"]), "macd_signal": _clean(df["macd_signal"]),
        "macd_hist": _clean(df["macd_hist"]),
    } 