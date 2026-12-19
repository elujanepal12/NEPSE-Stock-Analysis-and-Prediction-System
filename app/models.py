from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def utcnow():
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"
    user_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)      # salted hash, never plain text
    role = db.Column(db.String(20), nullable=False, default="user")  # 'user' or 'administrator'
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow)


class Company(db.Model):
    __tablename__ = "companies"
    company_id = db.Column(db.Integer, primary_key=True)
    company_name = db.Column(db.String(150), nullable=False)
    symbol = db.Column(db.String(30), unique=True, nullable=False, index=True)
    sector = db.Column(db.String(100))
    is_active = db.Column(db.Boolean, nullable=False, default=True)


class HistoricalStockPrice(db.Model):
    __tablename__ = "historical_stock_prices"
    price_id = db.Column(db.Integer, primary_key=True)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"), nullable=False)
    trading_date = db.Column(db.Date, nullable=False)
    open = db.Column(db.Numeric(12, 2))
    high = db.Column(db.Numeric(12, 2))
    low = db.Column(db.Numeric(12, 2))
    close = db.Column(db.Numeric(12, 2), nullable=False)
    volume = db.Column(db.BigInteger)
    total_trades = db.Column(db.Integer)
    source = db.Column(db.String(150))
    collected_at = db.Column(db.DateTime(timezone=True), default=utcnow)
    __table_args__ = (db.UniqueConstraint("company_id", "trading_date", name="uq_company_date"),)  # FR-04


class TechnicalIndicator(db.Model):
    __tablename__ = "technical_indicators"
    indicator_id = db.Column(db.Integer, primary_key=True)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"), nullable=False)
    indicator_date = db.Column(db.Date, nullable=False)
    moving_average = db.Column(db.Float)
    rsi = db.Column(db.Float)
    macd = db.Column(db.Float)
    __table_args__ = (db.UniqueConstraint("company_id", "indicator_date", name="uq_indicator_company_date"),)


class MLModel(db.Model):
    __tablename__ = "models"
    model_id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(80), unique=True, nullable=False)
    model_type = db.Column(db.String(30), nullable=False)   # 'baseline' or 'machine_learning'


class PredictionResult(db.Model):
    __tablename__ = "prediction_results"
    prediction_id = db.Column(db.Integer, primary_key=True)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"), nullable=False)
    model_id = db.Column(db.Integer, db.ForeignKey("models.model_id"), nullable=False)
    prediction_date = db.Column(db.Date, nullable=False)    # date the prediction was made
    data_as_of = db.Column(db.Date, nullable=False)         # latest data date used (FR-11)
    horizon = db.Column(db.Integer, nullable=False)         # 1, 5, 10 or 15 sessions
    predicted_price = db.Column(db.Float)
    predicted_return = db.Column(db.Float)
    predicted_trend = db.Column(db.String(20))              # 'uptrend', 'downtrend', 'sideways'
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow)


class ModelEvaluationResult(db.Model):
    __tablename__ = "model_evaluation_results"
    evaluation_id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.Integer, db.ForeignKey("models.model_id"), nullable=False)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"))  # NULL = pooled over companies
    horizon = db.Column(db.Integer, nullable=False)
    validation_run = db.Column(db.String(80))
    mae = db.Column(db.Float)
    rmse = db.Column(db.Float)
    directional_accuracy = db.Column(db.Float)
    accuracy = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    n_test = db.Column(db.Integer)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow)


class Watchlist(db.Model):
    __tablename__ = "watchlists"
    watchlist_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.user_id"), nullable=False)
    watchlist_name = db.Column(db.String(100), nullable=False)


class WatchlistItem(db.Model):
    __tablename__ = "watchlist_items"
    item_id = db.Column(db.Integer, primary_key=True)
    watchlist_id = db.Column(db.Integer, db.ForeignKey("watchlists.watchlist_id"), nullable=False)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"), nullable=False)
    __table_args__ = (db.UniqueConstraint("watchlist_id", "company_id", name="uq_watchlist_company"),)


class Portfolio(db.Model):
    __tablename__ = "portfolios"
    portfolio_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.user_id"), nullable=False)
    portfolio_name = db.Column(db.String(100), nullable=False)


class PortfolioHolding(db.Model):
    __tablename__ = "portfolio_holdings"
    holding_id = db.Column(db.Integer, primary_key=True)
    portfolio_id = db.Column(db.Integer, db.ForeignKey("portfolios.portfolio_id"), nullable=False)
    company_id = db.Column(db.Integer, db.ForeignKey("companies.company_id"), nullable=False)
    shares = db.Column(db.Integer, nullable=False)
    purchase_price = db.Column(db.Numeric(12, 2), nullable=False)
    purchase_date = db.Column(db.Date, nullable=False)


class DataCollectionRecord(db.Model):
    __tablename__ = "data_collection_records"
    collection_id = db.Column(db.Integer, primary_key=True)
    collection_date = db.Column(db.DateTime(timezone=True), default=utcnow)
    source = db.Column(db.String(200))
    status = db.Column(db.String(30))                       # 'success' or 'failed'
    records_collected = db.Column(db.Integer)
    error_message = db.Column(db.Text)

class TrainingJob(db.Model):
    __tablename__ = "training_jobs"
    job_id = db.Column(db.Integer, primary_key=True)
    started_at = db.Column(db.DateTime(timezone=True), default=utcnow)
    finished_at = db.Column(db.DateTime(timezone=True))
    status = db.Column(db.String(20), nullable=False, default="running")   # running, success, failed
    message = db.Column(db.Text)
    started_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))
