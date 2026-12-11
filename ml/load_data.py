import pandas as pd

QUOTED = ["symbol", "date", "created_at", "updated_at"]

def load_raw(path):
    df = pd.read_csv(path)
    for c in QUOTED:
        df[c] = df[c].astype(str).str.strip().str.strip("'\"")
    return df.drop(columns=["vwap", "ltp", "deleted_at"], errors="ignore")