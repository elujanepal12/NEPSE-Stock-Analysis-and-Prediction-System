# ml/validation.py
import pandas as pd

REQUIRED = ["symbol", "date", "open", "high", "low", "close", "volume"]
NUMERIC = ["open", "high", "low", "close", "volume"]

def validate_prices(df: pd.DataFrame):
    """Returns (valid_df, rejected_df). Never invents missing closes."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["reason"] = ""

    def flag(mask, msg):
        df.loc[mask, "reason"] += msg + "; "

    flag(df["date"].isna(), "bad date")
    flag(df["close"].isna(), "missing close")
    flag((df[NUMERIC] < 0).any(axis=1), "negative value")
    flag(df["high"] < df["low"], "high < low")
    flag(df.duplicated(["symbol", "date"], keep="first"), "duplicate")

    rejected = df[df["reason"] != ""]
    valid = df[df["reason"] == ""].drop(columns="reason")
    return valid.sort_values(["symbol", "date"]), rejected