from flask import Blueprint, abort, redirect, render_template, request, url_for
from sqlalchemy import func, select

from ..models import Company, HistoricalStockPrice
from ..security import login_required
from ..services.market import RANGES, add_indicators, chart_payload, classify_trend, load_prices

bp = Blueprint("companies", __name__)
MIN_SESSIONS = 20   # hides instruments with almost no history


@bp.route("/")
def home():
    return redirect(url_for("companies.list_companies"))


@bp.route("/companies")
@login_required
def list_companies():
    q = request.args.get("q", "").strip()[:50]
    page = request.args.get("page", 1, type=int)

    enough_history = (select(HistoricalStockPrice.company_id)
                      .group_by(HistoricalStockPrice.company_id)
                      .having(func.count() >= MIN_SESSIONS))
    query = Company.query.filter(Company.is_active.is_(True),
                                 Company.company_id.in_(enough_history))
    if q:
        needle = q.lower()
        query = query.filter(
            func.lower(Company.symbol).contains(needle, autoescape=True)
            | func.lower(Company.company_name).contains(needle, autoescape=True))
    pagination = query.order_by(Company.symbol).paginate(page=max(page, 1), per_page=25, error_out=False)
    return render_template("companies/list.html", pagination=pagination, q=q)


@bp.route("/companies/<symbol>")
@login_required
def company_detail(symbol):
    company = Company.query.filter_by(symbol=symbol.upper()).first()
    if company is None:
        abort(404)

    df = load_prices(company.company_id)
    if df.empty:
        return render_template("companies/detail.html", company=company, empty=True)

    df = add_indicators(df)
    trend = classify_trend(df)
    rng = request.args.get("range", "3m")
    if rng not in RANGES:
        rng = "3m"
    shown = df if RANGES[rng] is None else df.tail(RANGES[rng])

    last = df.iloc[-1]
    return render_template(
        "companies/detail.html", company=company, empty=False, trend=trend, rng=rng,
        ranges=list(RANGES), chart=chart_payload(shown),
        last_date=last["date"], last_close=last["close"], sessions=len(df))