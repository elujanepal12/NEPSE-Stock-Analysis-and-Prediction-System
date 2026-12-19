import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from ..models import Company, HistoricalStockPrice, TrainingJob, db, utcnow

STALE_AFTER = timedelta(minutes=30)
STEP_TIMEOUT = 1500          # seconds per step
STEPS = ["ml.run_baseline", "ml.run_trend", "ml.run_arima", "ml.train_and_store"]


def export_prices_csv(path):
    rows = db.session.execute(
        select(Company.symbol, HistoricalStockPrice.trading_date, HistoricalStockPrice.open,
               HistoricalStockPrice.high, HistoricalStockPrice.low, HistoricalStockPrice.close,
               HistoricalStockPrice.volume, HistoricalStockPrice.total_trades)
        .select_from(HistoricalStockPrice)
        .join(Company, Company.company_id == HistoricalStockPrice.company_id)
        .order_by(Company.symbol, HistoricalStockPrice.trading_date)).all()
    df = pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close",
                                     "volume", "total_trades"])
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return len(df)


def refresh_stale():
    """A job still marked running after STALE_AFTER was interrupted (for example by a restart)."""
    cutoff = datetime.now(timezone.utc) - STALE_AFTER
    for job in TrainingJob.query.filter_by(status="running").all():
        started = job.started_at
        if started is not None and started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        if started is None or started < cutoff:
            job.status = "failed"
            job.message = "Interrupted: the server restarted or the job timed out."
            job.finished_at = utcnow()
    db.session.commit()


def start_job(app, user_id):
    if TrainingJob.query.filter_by(status="running").first():
        return None
    job = TrainingJob(status="running", started_by=user_id)
    db.session.add(job)
    db.session.commit()
    threading.Thread(target=_run, args=(app, job.job_id), daemon=True).start()
    return job.job_id


def _run(app, job_id):
    with app.app_context():
        root = Path(app.root_path).parent
        status, message = "success", ""
        try:
            n = export_prices_csv(root / "data" / "clean_prices.csv")
            for module in STEPS:
                proc = subprocess.run([sys.executable, "-m", module], cwd=root,
                                      capture_output=True, text=True, timeout=STEP_TIMEOUT)
                if proc.returncode != 0:
                    lines = (proc.stderr or "").strip().splitlines()
                    raise RuntimeError(f"{module} failed: {lines[-1] if lines else 'no error output'}")
            message = f"Exported {n:,} price rows, re-ran the evaluations and refreshed stored predictions."
        except Exception as exc:
            db.session.rollback()
            status = "failed"
            message = (str(exc) if isinstance(exc, RuntimeError)
                       else f"{type(exc).__name__}: {str(exc)}")[:500]
        job = db.session.get(TrainingJob, job_id)
        job.status, job.message, job.finished_at = status, message, utcnow()
        db.session.commit()
        db.session.remove()
