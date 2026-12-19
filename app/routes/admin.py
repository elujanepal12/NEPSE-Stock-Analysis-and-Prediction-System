import re

from flask import Blueprint, abort, current_app, flash, g, redirect, render_template, request, url_for
from sqlalchemy import func
from werkzeug.utils import secure_filename

from ..models import (Company, DataCollectionRecord, HistoricalStockPrice, Portfolio, PortfolioHolding,
                      PredictionResult, TrainingJob, User, Watchlist, WatchlistItem, db)
from ..security import admin_required
from ..services import ingest, training

bp = Blueprint("admin", __name__, url_prefix="/admin")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
bp.record_once(lambda state: state.app.config.setdefault("MAX_CONTENT_LENGTH", MAX_UPLOAD_BYTES))
SYMBOL_RE = re.compile(r"^[A-Z0-9]{1,30}$")


# ---------- dashboard ----------

@bp.route("/")
@admin_required
def dashboard():
    training.refresh_stale()
    stats = {
        "users": User.query.count(),
        "companies": Company.query.count(),
        "price_rows": HistoricalStockPrice.query.count(),
        "latest_date": db.session.query(func.max(HistoricalStockPrice.trading_date)).scalar(),
        "predictions": PredictionResult.query.count(),
    }
    logs = DataCollectionRecord.query.order_by(DataCollectionRecord.collection_id.desc()).limit(10).all()
    jobs = TrainingJob.query.order_by(TrainingJob.job_id.desc()).limit(5).all()
    running = any(j.status == "running" for j in jobs)
    return render_template("admin/dashboard.html", stats=stats, logs=logs, jobs=jobs, running=running)


@bp.post("/training/start")
@admin_required
def start_training():
    training.refresh_stale()
    job_id = training.start_job(current_app._get_current_object(), g.user.user_id)
    if job_id is None:
        flash("A training job is already running.", "error")
    else:
        flash("Training job started. It takes a few minutes. Refresh this page to see progress.", "success")
    return redirect(url_for("admin.dashboard"))


# ---------- users ----------

@bp.route("/users")
@admin_required
def users():
    q = request.args.get("q", "").strip()[:100]
    query = User.query
    if q:
        needle = q.lower()
        query = query.filter(func.lower(User.email).contains(needle, autoescape=True)
                             | func.lower(User.name).contains(needle, autoescape=True))
    return render_template("admin/users.html", users=query.order_by(User.user_id).limit(200).all(), q=q)


def _managed_user(user_id):
    user = db.session.get(User, user_id)
    if user is None:
        abort(404)
    if user.user_id == g.user.user_id or user.role == "administrator":
        flash("Administrator accounts cannot be suspended or deleted here.", "error")
        return None
    return user


@bp.post("/users/<int:user_id>/toggle")
@admin_required
def toggle_user(user_id):
    user = _managed_user(user_id)
    if user:
        user.is_active = not user.is_active
        db.session.commit()
        flash(f"{user.email} was {'reactivated' if user.is_active else 'suspended'}.", "success")
    return redirect(url_for("admin.users"))


@bp.post("/users/<int:user_id>/delete")
@admin_required
def delete_user(user_id):
    user = _managed_user(user_id)
    if user:
        watchlist_ids = [w.watchlist_id for w in Watchlist.query.filter_by(user_id=user.user_id)]
        portfolio_ids = [p.portfolio_id for p in Portfolio.query.filter_by(user_id=user.user_id)]
        if watchlist_ids:
            WatchlistItem.query.filter(WatchlistItem.watchlist_id.in_(watchlist_ids)).delete(synchronize_session=False)
        if portfolio_ids:
            PortfolioHolding.query.filter(PortfolioHolding.portfolio_id.in_(portfolio_ids)).delete(synchronize_session=False)
        Watchlist.query.filter_by(user_id=user.user_id).delete(synchronize_session=False)
        Portfolio.query.filter_by(user_id=user.user_id).delete(synchronize_session=False)
        email = user.email
        db.session.delete(user)
        db.session.commit()
        flash(f"{email} was deleted.", "success")
    return redirect(url_for("admin.users"))


# ---------- companies ----------

def _check_company_form(form, creating):
    symbol = form.get("symbol", "").strip().upper()
    name = form.get("company_name", "").strip()
    sector = form.get("sector", "").strip()
    errors = []
    if creating:
        if not SYMBOL_RE.match(symbol):
            errors.append("Symbol must be 1 to 30 letters or digits.")
        elif Company.query.filter_by(symbol=symbol).first():
            errors.append("That symbol already exists.")
    if not 1 <= len(name) <= 150:
        errors.append("Company name must be 1 to 150 characters.")
    if len(sector) > 100:
        errors.append("Sector must be at most 100 characters.")
    return symbol, name, sector, errors


@bp.route("/companies")
@admin_required
def companies():
    q = request.args.get("q", "").strip()[:50]
    page = request.args.get("page", 1, type=int)
    query = Company.query
    if q:
        needle = q.lower()
        query = query.filter(func.lower(Company.symbol).contains(needle, autoescape=True)
                             | func.lower(Company.company_name).contains(needle, autoescape=True))
    pagination = query.order_by(Company.symbol).paginate(page=max(page, 1), per_page=25, error_out=False)
    ids = [c.company_id for c in pagination.items]
    counts = {}
    if ids:
        counts = dict(db.session.query(HistoricalStockPrice.company_id, func.count())
                      .filter(HistoricalStockPrice.company_id.in_(ids))
                      .group_by(HistoricalStockPrice.company_id).all())
    return render_template("admin/companies.html", pagination=pagination, q=q, counts=counts)


@bp.route("/companies/new", methods=["GET", "POST"])
@admin_required
def new_company():
    if request.method == "POST":
        symbol, name, sector, errors = _check_company_form(request.form, creating=True)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("admin/company_form.html", company=None, values=request.form), 400
        db.session.add(Company(symbol=symbol, company_name=name, sector=sector or None))
        db.session.commit()
        flash(f"{symbol} was added.", "success")
        return redirect(url_for("admin.companies"))
    return render_template("admin/company_form.html", company=None, values={})


@bp.route("/companies/<int:company_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_company(company_id):
    company = db.session.get(Company, company_id)
    if company is None:
        abort(404)
    if request.method == "POST":
        _, name, sector, errors = _check_company_form(request.form, creating=False)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("admin/company_form.html", company=company, values=request.form), 400
        company.company_name, company.sector = name, sector or None
        db.session.commit()
        flash(f"{company.symbol} was updated.", "success")
        return redirect(url_for("admin.companies"))
    values = {"company_name": company.company_name, "sector": company.sector or ""}
    return render_template("admin/company_form.html", company=company, values=values)


@bp.post("/companies/<int:company_id>/toggle")
@admin_required
def toggle_company(company_id):
    company = db.session.get(Company, company_id)
    if company is None:
        abort(404)
    company.is_active = not company.is_active
    db.session.commit()
    flash(f"{company.symbol} was {'activated' if company.is_active else 'deactivated'}.", "success")
    return redirect(url_for("admin.companies"))


# ---------- data upload ----------

@bp.route("/upload", methods=["GET", "POST"])
@admin_required
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if file is None or not file.filename:
            flash("Choose a CSV or Excel file first.", "error")
            return render_template("admin/upload.html", report=None), 400
        data = file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            flash("The file is larger than 25 MB.", "error")
            return render_template("admin/upload.html", report=None), 400
        report = ingest.process_upload(secure_filename(file.filename) or "upload", data)
        return render_template("admin/upload.html", report=report), (200 if report["ok"] else 400)
    return render_template("admin/upload.html", report=None)
