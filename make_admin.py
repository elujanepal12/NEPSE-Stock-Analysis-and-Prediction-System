import sys

from app import create_app
from app.models import User, db

if len(sys.argv) != 2:
    sys.exit("Usage: python make_admin.py user@example.com")

app = create_app()
with app.app_context():
    user = User.query.filter_by(email=sys.argv[1].strip().lower()).first()
    if user is None:
        sys.exit("No user with that email. Register first, then run this again.")
    user.role = "administrator"
    db.session.commit()
    print(f"{user.email} is now an administrator.")