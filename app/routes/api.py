from flask import Blueprint, jsonify, request

from ..models import Company, HistoricalStockPrice
from ..security import api_login_required

bp = Blueprint("api", __name__)


@bp.get("/companies/<symbol>/prices")
@api_login_required
def prices(symbol):
    company = Company.query.filter_by(symbol=symbol.upper()).first()
    if company is None:
        return jsonify(error="Company not found"), 404

    try:
        page = int(request.args.get("page", 1))
        per_page = int(request.args.get("per_page", 50))
    except ValueError:
        return jsonify(error="page and per_page must be integers"), 400
    if page < 1 or per_page < 1:
        return jsonify(error="page and per_page must be at least 1"), 400
    per_page = min(per_page, 200)

    p = (HistoricalStockPrice.query.filter_by(company_id=company.company_id)
         .order_by(HistoricalStockPrice.trading_date.desc())
         .paginate(page=page, per_page=per_page, error_out=False))
    return jsonify(
        symbol=company.symbol, page=p.page, pages=p.pages, total=p.total,
        items=[{"date": r.trading_date.isoformat(), "open": float(r.open), "high": float(r.high),
                "low": float(r.low), "close": float(r.close), "volume": r.volume}
               for r in p.items])