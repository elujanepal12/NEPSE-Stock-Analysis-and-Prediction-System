import io
from datetime import date

from werkzeug.security import generate_password_hash

from app.models import (Company, DataCollectionRecord, HistoricalStockPrice, TrainingJob, User,
                        Watchlist, WatchlistItem, db)


def set_csrf(client):
    with client.session_transaction() as s:
        s["csrf_token"] = "tok"
    return "tok"


def post(client, url, **data):
    data["csrf_token"] = set_csrf(client)
    return client.post(url, data=data)


def add_user(email="u@x.com", role="user", active=True):
    u = User(name="Tester", email=email, role=role, is_active=active,
             password_hash=generate_password_hash("password123"))
    db.session.add(u)
    db.session.commit()
    return u


def login(client, email):
    return post(client, "/login", email=email, password="password123")


def admin_client(client):
    add_user("admin@x.com", role="administrator")
    login(client, "admin@x.com")
    return client


def upload(client, content, filename="prices.csv"):
    token = set_csrf(client)
    return client.post("/admin/upload", content_type="multipart/form-data",
                       data={"csrf_token": token, "file": (io.BytesIO(content.encode()), filename)})


CSV = (
    "symbol,date,open,high,low,close,volume\n"
    "'ABC',2026-01-01,10,12,9,11,100\n"
    "'ABC',2026-01-02,11,13,10,12,120\n"
    "'ABC',2026-01-03,12,8,13,12,90\n"
    "'ABC',2026-01-04,12,13,11,,80\n"
    "'ABC',2026-01-01,10,12,9,99,100\n"
)


# ---------- access control ----------

def test_anonymous_users_are_sent_to_login(client):
    for url in ["/admin/", "/admin/users", "/admin/companies", "/admin/upload"]:
        r = client.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_normal_users_get_403_on_every_admin_page(client):
    add_user("user@x.com")
    login(client, "user@x.com")
    for url in ["/admin/", "/admin/users", "/admin/companies", "/admin/companies/new", "/admin/upload"]:
        assert client.get(url).status_code == 403
    assert post(client, "/admin/training/start").status_code == 403
    assert post(client, "/admin/users/1/toggle").status_code == 403
    assert TrainingJob.query.count() == 0


def test_normal_users_do_not_see_the_admin_link(client):
    add_user("user@x.com")
    login(client, "user@x.com")
    assert b"/admin/" not in client.get("/companies").data


def test_admin_can_open_the_dashboard(client):
    admin_client(client)
    r = client.get("/admin/")
    assert r.status_code == 200 and b"Administration" in r.data


# ---------- user management ----------

def test_suspended_user_cannot_log_in(app, client):
    user = add_user("target@x.com")
    admin_client(client)
    assert post(client, f"/admin/users/{user.user_id}/toggle").status_code == 302
    assert db.session.get(User, user.user_id).is_active is False
    assert login(app.test_client(), "target@x.com").status_code == 401


def test_administrators_and_self_are_protected(client):
    other_admin = add_user("other@x.com", role="administrator")
    me = add_user("admin@x.com", role="administrator")
    login(client, "admin@x.com")
    for uid in (other_admin.user_id, me.user_id):
        post(client, f"/admin/users/{uid}/toggle")
        post(client, f"/admin/users/{uid}/delete")
        assert db.session.get(User, uid) is not None
        assert db.session.get(User, uid).is_active is True


def test_deleting_a_user_removes_their_watchlists(client):
    user = add_user("target@x.com")
    company = Company(symbol="HBL", company_name="HBL")
    db.session.add(company)
    db.session.flush()
    wl = Watchlist(user_id=user.user_id, watchlist_name="mine")
    db.session.add(wl)
    db.session.flush()
    db.session.add(WatchlistItem(watchlist_id=wl.watchlist_id, company_id=company.company_id))
    db.session.commit()

    admin_client(client)
    assert post(client, f"/admin/users/{user.user_id}/delete").status_code == 302
    assert db.session.get(User, user.user_id) is None
    assert Watchlist.query.count() == 0 and WatchlistItem.query.count() == 0


# ---------- company management ----------

def test_add_company_validates_input(client):
    admin_client(client)
    assert post(client, "/admin/companies/new", symbol="bad symbol!", company_name="X").status_code == 400
    assert post(client, "/admin/companies/new", symbol="ok", company_name="").status_code == 400
    assert Company.query.count() == 0

    assert post(client, "/admin/companies/new", symbol="nabil", company_name="Nabil Bank",
                sector="Banks").status_code == 302
    assert Company.query.filter_by(symbol="NABIL").one().company_name == "Nabil Bank"
    assert post(client, "/admin/companies/new", symbol="NABIL", company_name="Again").status_code == 400
    assert Company.query.count() == 1


def test_edit_and_deactivate_company(client):
    admin_client(client)
    c = Company(symbol="HBL", company_name="HBL")
    db.session.add(c)
    db.session.commit()

    assert post(client, f"/admin/companies/{c.company_id}/edit",
                company_name="Himalayan Bank", sector="Banks").status_code == 302
    assert db.session.get(Company, c.company_id).company_name == "Himalayan Bank"

    assert post(client, f"/admin/companies/{c.company_id}/toggle").status_code == 302
    assert db.session.get(Company, c.company_id).is_active is False


# ---------- upload ----------

def test_upload_reports_rejections_and_stores_only_valid_rows(client):
    admin_client(client)
    r = upload(client, CSV)
    assert r.status_code == 200
    assert HistoricalStockPrice.query.count() == 2                 # rows 1 and 2 only
    assert Company.query.filter_by(symbol="ABC").count() == 1      # quotes stripped
    assert b"high &lt; low" in r.data
    assert b"missing close" in r.data
    assert b"duplicate" in r.data
    log = DataCollectionRecord.query.one()
    assert log.status == "success" and log.records_collected == 2


def test_duplicate_upload_does_not_overwrite_or_add_rows(client):
    admin_client(client)
    upload(client, CSV)
    r = upload(client, CSV)
    assert r.status_code == 200
    assert HistoricalStockPrice.query.count() == 2
    assert float(HistoricalStockPrice.query.order_by(HistoricalStockPrice.price_id).first().close) == 11.0


def test_upload_with_missing_column_is_refused_and_logged(client):
    admin_client(client)
    r = upload(client, "symbol,date,open,high,low,close\n'ABC',2026-01-01,1,2,1,2\n")
    assert r.status_code == 400 and b"Missing required columns" in r.data
    assert HistoricalStockPrice.query.count() == 0
    assert DataCollectionRecord.query.one().status == "failed"


def test_upload_rejects_other_file_types(client):
    admin_client(client)
    assert upload(client, CSV, filename="prices.txt").status_code == 400
    assert HistoricalStockPrice.query.count() == 0


# ---------- background training ----------

def test_second_training_job_is_refused_while_one_is_running(client):
    admin_client(client)
    db.session.add(TrainingJob(status="running"))
    db.session.commit()
    post(client, "/admin/training/start")
    assert TrainingJob.query.count() == 1
