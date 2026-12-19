from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from app import create_app
from app.models import Company, MLModel, ModelEvaluationResult, PredictionResult, db
from ml.features.build import FEATURES, build_dataset

HORIZONS = (5, 10, 15)
TREND_LABELS = {0: "downtrend", 1: "sideways", 2: "uptrend"}

REGRESSORS = {
    "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
}
CLASSIFIERS = {
    "Logistic Regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    "XGBoost": lambda: XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
}

NAME_MAP = {
    "Naive (return=0)": ("Naive forecast", "baseline"),
    "ARIMA(1,0,1)": ("ARIMA(1,0,1)", "baseline"),
    "Majority direction (train window)": ("Majority direction", "baseline"),
    "Majority class (baseline)": ("Majority class", "baseline"),
}

EVAL_FILES = [
    ("results/next_return_summary.csv", 1, "Pooled walk-forward, 30 companies"),
    ("results/arima_vs_naive_summary.csv", 1, "ARIMA comparison, 10 companies"),
    ("results/trend_5_summary.csv", 5, "Pooled walk-forward, 30 companies"),
    ("results/trend_10_summary.csv", 10, "Pooled walk-forward, 30 companies"),
    ("results/trend_15_summary.csv", 15, "Pooled walk-forward, 30 companies"),
]


def num(v):
    return None if v is None or pd.isna(v) else float(v)


def get_model(name, model_type):
    m = MLModel.query.filter_by(model_name=name).first()
    if m is None:
        m = MLModel(model_name=name, model_type=model_type)
        db.session.add(m)
        db.session.flush()
    return m.model_id


def store_evaluations():
    ModelEvaluationResult.query.delete()
    count = 0
    for path, horizon, run in EVAL_FILES:
        if not Path(path).exists():
            print(f"Skipped (file not found): {path}")
            continue
        table = pd.read_csv(path, index_col=0)
        for raw_name, r in table.iterrows():
            name, mtype = NAME_MAP.get(raw_name, (raw_name, "machine_learning"))
            db.session.add(ModelEvaluationResult(
                model_id=get_model(name, mtype), company_id=None, horizon=horizon,
                validation_run=run, mae=num(r.get("MAE")), rmse=num(r.get("RMSE")),
                directional_accuracy=num(r.get("directional_accuracy")),
                accuracy=num(r.get("accuracy")), f1_score=num(r.get("macro_F1")),
                n_test=int(r["n_test"])))
            count += 1
    db.session.commit()
    print(f"Stored {count} evaluation rows")


def store_predictions():
    PredictionResult.query.delete()

    df = pd.read_csv("data/clean_prices.csv", parse_dates=["date"])
    stats = df.groupby("symbol").agg(rows=("close", "size"), trades=("total_trades", "median"))
    symbols = list(stats[stats.rows >= 150].sort_values("trades", ascending=False).head(30).index)
    data = build_dataset(df, symbols)

    ids = {c.symbol: c.company_id for c in Company.query.filter(Company.symbol.in_(symbols))}
    latest = data.sort_values(["symbol", "date"]).groupby("symbol").tail(1)
    latest = latest[latest["date"] == latest["date"].max()]
    as_of = latest["date"].max().date()
    today = datetime.now(timezone.utc).date()
    print(f"Predicting for {len(latest)} companies using data up to {as_of}")

    def add(row, model_id, horizon, price=None, ret=None, trend=None):
        db.session.add(PredictionResult(
            company_id=int(ids[row["symbol"]]), model_id=model_id, prediction_date=today,
            data_as_of=as_of, horizon=horizon, predicted_price=price,
            predicted_return=ret, predicted_trend=trend))

    # Next session: baseline and regression models
    naive_id = get_model("Naive forecast", "baseline")
    for _, row in latest.iterrows():
        add(row, naive_id, 1, price=float(row["close"]), ret=0.0)

    train = data.dropna(subset=["y_next_ret"])
    for name, make in REGRESSORS.items():
        model_id = get_model(name, "machine_learning")
        model = make().fit(train[FEATURES], train["y_next_ret"])
        for (_, row), p in zip(latest.iterrows(), model.predict(latest[FEATURES])):
            add(row, model_id, 1, price=float(row["close"] * (1 + p)), ret=float(p))

    # 5, 10 and 15 session trend: baseline and classifiers
    for h in HORIZONS:
        target = f"y_trend_{h}"
        d = data.dropna(subset=[target])
        y = d[target].astype(int).values
        classes = np.sort(np.unique(y))

        majority_id = get_model("Majority class", "baseline")
        label = TREND_LABELS[int(pd.Series(y).mode()[0])]
        for _, row in latest.iterrows():
            add(row, majority_id, h, trend=label)

        for name, make in CLASSIFIERS.items():
            model_id = get_model(name, "machine_learning")
            model = make()
            if name == "XGBoost":
                model.fit(d[FEATURES], np.searchsorted(classes, y))
                pred = classes[model.predict(latest[FEATURES])]
            else:
                model.fit(d[FEATURES], y)
                pred = model.predict(latest[FEATURES])
            for (_, row), p in zip(latest.iterrows(), pred):
                add(row, model_id, h, trend=TREND_LABELS[int(p)])

    db.session.commit()
    print(f"Stored {PredictionResult.query.count()} predictions")


if __name__ == "__main__":
    app = create_app()
    with app.app_context():
        db.create_all()
        store_evaluations()
        store_predictions()