from flask import Blueprint, abort, render_template

from ..models import Company, MLModel, ModelEvaluationResult, PredictionResult, db
from ..security import login_required

bp = Blueprint("predictions", __name__)


@bp.route("/companies/<symbol>/predictions")
@login_required
def company_predictions(symbol):
    company = Company.query.filter_by(symbol=symbol.upper()).first()
    if company is None:
        abort(404)

    rows = (db.session.query(PredictionResult, MLModel)
            .join(MLModel, PredictionResult.model_id == MLModel.model_id)
            .filter(PredictionResult.company_id == company.company_id)
            .order_by(PredictionResult.horizon, MLModel.model_type, MLModel.model_name)
            .all())

    next_session = [(p, m) for p, m in rows if p.horizon == 1]
    trends = [(h, [(p, m) for p, m in rows if p.horizon == h]) for h in (5, 10, 15)]
    as_of = rows[0][0].data_as_of if rows else None
    return render_template("predictions/company.html", company=company, as_of=as_of,
                           next_session=next_session, trends=trends, has_rows=bool(rows))


@bp.route("/models")
@login_required
def model_comparison():
    rows = (db.session.query(ModelEvaluationResult, MLModel)
            .join(MLModel, ModelEvaluationResult.model_id == MLModel.model_id)
            .order_by(ModelEvaluationResult.horizon, ModelEvaluationResult.validation_run,
                      MLModel.model_type, MLModel.model_name)
            .all())

    sections = {}
    for e, m in rows:
        sections.setdefault((e.horizon, e.validation_run), []).append((e, m))

    out = []
    for (horizon, run), items in sorted(sections.items()):
        title = "Next-session return" if horizon == 1 else f"{horizon}-session trend"
        out.append({"title": title, "run": run, "classification": horizon != 1, "rows": items})
    return render_template("predictions/models.html", sections=out)
