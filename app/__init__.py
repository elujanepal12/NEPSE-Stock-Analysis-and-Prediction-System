from datetime import timedelta

from flask import Flask, render_template

from .config import Config
from .models import db


def create_app(config=Config):
    app = Flask(__name__)
    app.config.from_object(config)
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=2),   # sessions expire
    )
    db.init_app(app)

    from .security import init_security
    init_security(app)

    from .routes.auth import bp as auth_bp
    from .routes.companies import bp as companies_bp
    from .routes.api import bp as api_bp
    from .routes.predictions import bp as predictions_bp
    from .routes.admin import bp as admin_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(companies_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    app.register_blueprint(predictions_bp)
    app.register_blueprint(admin_bp)

    # Errors are shown without stack traces
    for code, message in [(400, "Bad request"), (403, "You do not have access to this page"),
                          (404, "Page not found"), (500, "Something went wrong")]:
        def handler(e, code=code, message=message):
            return render_template("error.html", code=code, message=message), code
        app.register_error_handler(code, handler)

    return app
