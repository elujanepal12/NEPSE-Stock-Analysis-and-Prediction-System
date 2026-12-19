import io
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import insert, select

from ml.validation import REQUIRED, validate_prices

from ..models import Company, DataCollectionRecord, HistoricalStockPrice, db, utcnow

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
CHUNK = 5000


class UploadError(ValueError):
    """A problem with the file that is safe to show to the administrator."""


def read_table(filename, data):
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError("Upload a .csv or .xlsx file.")
    try:
        df = pd.read_csv(io.BytesIO(data)) if ext == ".csv" else pd.read_excel(io.BytesIO(data))
    except Exception:
        raise UploadError("The file could not be read. Check that it is a valid CSV or Excel file.")
    if df.empty:
        raise UploadError("The file has no rows.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise UploadError("Missing required columns: " + ", ".join(missing))
    return df


def _clean_text(series):
    return series.astype(str).str.strip().str.strip("'\"").str.strip()


def _log(source, status, count, error=None):
    db.session.add(DataCollectionRecord(source=source[:200], status=status,
                                        records_collected=count, error_message=error))
    db.session.commit()


def process_upload(filename, data):
    source = f"admin upload: {filename}"[:150]
    try:
        return _process(filename, data, source)
    except UploadError as exc:
        db.session.rollback()
        _log(source, "failed", 0, str(exc))
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        db.session.rollback()
        _log(source, "failed", 0, type(exc).__name__)
        return {"ok": False,
                "error": "The upload failed unexpectedly. Nothing was saved. See the collection log."}


def _process(filename, data, source):
    raw = read_table(filename, data)
    missing_values = {c: int(n) for c, n in raw[REQUIRED].isna().sum().items() if n}

    raw["symbol"] = _clean_text(raw["symbol"]).str.upper()
    raw["date"] = _clean_text(raw["date"])
    bad_symbol = raw["symbol"].isin(["", "NAN"]) | (raw["symbol"].str.len() > 30)
    bad_rows = raw[bad_symbol].assign(reason="bad or missing symbol; ")
    candidates = raw[~bad_symbol]

    valid, rejected = validate_prices(candidates)
    rejected = pd.concat([rejected, bad_rows])
    reasons = Counter(r.strip() for s in rejected["reason"] for r in s.split(";") if r.strip())

    sample = []
    for _, r in rejected.head(20).iterrows():
        d = r["date"]
        sample.append({
            "symbol": r["symbol"],
            "date": d.date().isoformat() if isinstance(d, pd.Timestamp) else (str(d) if pd.notna(d) else "—"),
            "close": "—" if pd.isna(r["close"]) else r["close"],
            "reason": r["reason"].strip("; "),
        })

    inserted = skipped = 0
    new_symbols = []
    date_min = date_max = None

    if not valid.empty:
        valid = valid.copy()
        valid["trading_date"] = valid["date"].dt.date
        if "total_trades" not in valid.columns:
            valid["total_trades"] = np.nan
        valid["total_trades"] = pd.to_numeric(valid["total_trades"], errors="coerce")

        symbols = sorted(valid["symbol"].unique())
        ids = {c.symbol: c.company_id for c in Company.query.filter(Company.symbol.in_(symbols))}
        for s in symbols:
            if s not in ids:
                company = Company(symbol=s, company_name=s)
                db.session.add(company)
                db.session.flush()
                ids[s] = company.company_id
                new_symbols.append(s)
        valid["company_id"] = valid["symbol"].map(ids).astype(int)

        stored = {(int(c), d) for c, d in db.session.execute(
            select(HistoricalStockPrice.company_id, HistoricalStockPrice.trading_date)
            .where(HistoricalStockPrice.company_id.in_(list(ids.values())))).all()}
        keep = [(int(c), d) not in stored for c, d in zip(valid["company_id"], valid["trading_date"])]
        fresh = valid[keep]
        skipped = len(valid) - len(fresh)

        def num(v, cast=float):
            return None if pd.isna(v) else cast(v)

        now = utcnow()
        records = [{
            "company_id": int(r.company_id), "trading_date": r.trading_date,
            "open": num(r.open), "high": num(r.high), "low": num(r.low), "close": float(r.close),
            "volume": num(r.volume, int), "total_trades": num(r.total_trades, int),
            "source": source, "collected_at": now,
        } for r in fresh.itertuples()]

        for i in range(0, len(records), CHUNK):
            db.session.execute(insert(HistoricalStockPrice), records[i:i + CHUNK])
        inserted = len(records)
        date_min, date_max = valid["trading_date"].min(), valid["trading_date"].max()

    _log(source, "success", inserted)
    return {
        "ok": True, "filename": filename, "rows_in_file": len(raw), "valid": len(valid),
        "rejected": len(rejected), "inserted": inserted, "already_stored": skipped,
        "new_symbols": new_symbols, "reasons": dict(reasons.most_common()), "sample": sample,
        "missing_values": missing_values, "date_min": date_min, "date_max": date_max,
    }
