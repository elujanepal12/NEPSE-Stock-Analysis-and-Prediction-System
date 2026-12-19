from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash

from app.models import Company, HistoricalStockPrice, User, db


def set_csrf(client):
    with client.session_transaction() as s:
        s["csrf_token"] = "tok"
    return "tok"


def post(client, url, **data):
    data["csrf_token"] = set_csrf(client)
    return client.post(url, data=data)


def add_user(email="a@b.com", password="password123", name="Tester", active=True):
    u = User(name=name, email=email, role="user", is_active=active,
             password_hash=generate_password_hash(password))
    db.session.add(u)
    db.session.commit()
    return u


def login(client, email="a@b.com", password="password123"):
    return post(client, "/login", email=email, password=password)


def seed_prices(n=3):
    c = Company(symbol="HBL", company_name="HBL")
    db.session.add(c)
    db.session.flush()
    for i in range(n):
        db.session.add(HistoricalStockPrice(
            company_id=c.company_id, trading_date=date(2026, 1, 1 + i),
            open=10, high=12, low=9, close=11, volume=100))
    db.session.commit()
    return c


# ---------- access control ----------

def test_company_pages_require_login(client):
    for url in ["/companies", "/companies/HBL", "/companies/HBL/predictions", "/models"]:
        r = client.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_api_requires_login(client):
    r = client.get("/api/companies/HBL/prices")
    assert r.status_code == 401
    assert r.get_json()["error"]


def test_post_without_csrf_token_is_rejected(client):
    r = client.post("/login", data={"email": "a@b.com", "password": "x"})
    assert r.status_code == 400


# ---------- registration and login ----------

def test_register_rejects_short_password(client):
    r = post(client, "/register", name="Alice", email="x@y.com",
             password="short", confirm_password="short")
    assert r.status_code == 400
    assert User.query.count() == 0


def test_register_rejects_mismatched_passwords(client):
    r = post(client, "/register", name="Alice", email="x@y.com",
             password="password123", confirm_password="password124")
    assert r.status_code == 400
    assert User.query.count() == 0


def test_register_rejects_duplicate_email(client):
    add_user(email="x@y.com")
    r = post(client, "/register", name="Alice", email="X@Y.com",
             password="password123", confirm_password="password123")
    assert r.status_code == 400
    assert User.query.count() == 1


def test_register_stores_a_salted_hash_not_the_password(client):
    for email in ["one@y.com", "two@y.com"]:
        r = post(client, "/register", name="Alice", email=email,
                 password="password123", confirm_password="password123")
        assert r.status_code == 302
    one, two = User.query.order_by(User.user_id).all()
    assert "password123" not in one.password_hash
    assert one.password_hash != two.password_hash      # different salts
    assert one.role == "user"


def test_login_with_wrong_password_fails(client):
    add_user()
    assert login(client, password="wrong-password").status_code == 401


def test_login_works_and_logout_ends_the_session(client):
    add_user()
    assert login(client).status_code == 302
    assert client.get("/companies").status_code == 200
    assert post(client, "/logout").status_code == 302
    assert client.get("/companies").status_code == 302


def test_suspended_user_cannot_log_in(client):
    add_user(active=False)
    assert login(client).status_code == 401


# ---------- injection, escaping and error pages ----------

def test_sql_injection_attempts_do_not_break_or_change_data(client):
    add_user()
    login(client)
    assert client.get("/companies?q=' OR '1'='1").status_code == 200
    assert client.get("/companies/HBL';DROP TABLE users;--").status_code == 404
    assert User.query.count() == 1


def test_user_input_is_escaped_in_pages(client):
    add_user(name="<script>alert(1)</script>")
    login(client)
    body = client.get("/companies").data
    assert b"<script>alert(1)</script>" not in body
    assert b"&lt;script&gt;" in body


def test_unknown_page_shows_friendly_error_without_stack_trace(client):
    add_user()
    login(client)
    r = client.get("/companies/NOPE")
    assert r.status_code == 404
    assert b"Traceback" not in r.data
    assert b"Page not found" in r.data


# ---------- data rules and API ----------

def test_one_price_record_per_company_and_date(client):
    c = seed_prices(1)
    db.session.add(HistoricalStockPrice(
        company_id=c.company_id, trading_date=date(2026, 1, 1),
        open=1, high=2, low=1, close=2, volume=1))
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()


def test_prices_api_pages_results_and_validates_input(client):
    seed_prices(3)
    add_user()
    login(client)

    r = client.get("/api/companies/HBL/prices?per_page=2")
    data = r.get_json()
    assert r.status_code == 200
    assert data["total"] == 3 and len(data["items"]) == 2 and data["pages"] == 2

    assert client.get("/api/companies/HBL/prices?page=abc").status_code == 400
    assert client.get("/api/companies/HBL/prices?page=0").status_code == 400
    assert client.get("/api/companies/NOPE/prices").status_code == 404
    assert len(client.get("/api/companies/HBL/prices?per_page=9999").get_json()["items"]) == 3
