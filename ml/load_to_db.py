import pandas as pd
from sqlalchemy.dialects.postgresql import insert

from app import create_app
from app.models import db, Company, HistoricalStockPrice, DataCollectionRecord, utcnow

CSV_PATH = "data/clean_prices.csv"
CHUNK = 5000

app = create_app()
with app.app_context():
    db.create_all()
    print("Tables ready.")

    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    df["trading_date"] = df["date"].dt.date
    print(f"Read {len(df)} rows from {CSV_PATH}")

    # Companies: the CSV has only symbols, so the name is set to the symbol for now
    existing = {c.symbol for c in Company.query.all()}
    new_symbols = sorted(set(df["symbol"]) - existing)
    db.session.add_all([Company(symbol=s, company_name=s) for s in new_symbols])
    db.session.commit()
    ids = {c.symbol: c.company_id for c in Company.query.all()}

    df["company_id"] = df["symbol"].map(ids)
    df["source"] = "admin CSV upload: stock_prices.csv"
    df["collected_at"] = utcnow()
    cols = ["company_id", "trading_date", "open", "high", "low", "close",
            "volume", "total_trades", "source", "collected_at"]
    rows = df[cols].to_dict("records")

    before = HistoricalStockPrice.query.count()
    stmt = insert(HistoricalStockPrice).on_conflict_do_nothing(
        index_elements=["company_id", "trading_date"])
    for i in range(0, len(rows), CHUNK):
        db.session.execute(stmt, rows[i:i + CHUNK])
    db.session.commit()
    after = HistoricalStockPrice.query.count()

    db.session.add(DataCollectionRecord(
        source="admin CSV upload: stock_prices.csv", status="success",
        records_collected=after - before))
    db.session.commit()

    print(f"Companies in DB: {Company.query.count()} ({len(new_symbols)} new)")
    print(f"Price rows: {before} -> {after} ({after - before} inserted)")