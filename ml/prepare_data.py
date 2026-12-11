from ml.load_data import load_raw
from ml.validation import validate_prices

df = load_raw("data/raw/stock_prices.csv")
valid, rejected = validate_prices(df)
print("valid:", len(valid), "| rejected:", len(rejected))
if len(rejected):
    print(rejected["reason"].value_counts().head(10))

counts = valid.groupby("symbol").size().sort_values(ascending=False)
print("\nSymbols with >=150 rows:", (counts >= 150).sum())
print("Symbols with >=100 rows:", (counts >= 100).sum())

days = valid["date"].drop_duplicates().sort_values()
gaps = days.diff().dt.days
print("\nTrading days:", len(days))
print("Gaps longer than 4 days (holidays or missing data):")
print(days[gaps > 4].dt.date.to_string())

liq = valid.groupby("symbol").agg(
    rows=("close", "size"),
    med_volume=("volume", "median"),
    med_trades=("total_trades", "median"),
    zero_volume_share=("volume", lambda s: (s == 0).mean()),
)
top = liq[liq.rows >= 150].sort_values("med_trades", ascending=False)
print("\nMost liquid full-history symbols:")
print(top.head(15))

valid.to_csv("data/clean_prices.csv", index=False)
rejected.to_csv("data/rejected_rows.csv", index=False)