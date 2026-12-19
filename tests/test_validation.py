import pandas as pd
import pytest

from ml.validation import validate_prices


def make_frame():
    rows = [
        # symbol, date, open, high, low, close, volume
        ("NABIL", "2026-01-01", 100, 105, 99, 102, 1000),    # 0 valid
        ("NABIL", "2026-01-02", 102, 106, 101, 104, 1200),   # 1 valid
        ("NABIL", "2026-01-03", 104, 100, 105, 103, 900),    # 2 high below low
        ("NABIL", "2026-01-04", 103, 107, 102, 105, -5),     # 3 negative volume
        ("NABIL", "2026-01-05", 105, 108, 104, None, 800),   # 4 missing close
        ("NABIL", "not-a-date", 105, 108, 104, 106, 700),    # 5 bad date
        ("NABIL", "2026-01-01", 100, 105, 99, 150, 1000),    # 6 duplicate of row 0
    ]
    return pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"])


def test_invalid_rows_are_rejected_and_valid_rows_kept():
    valid, rejected = validate_prices(make_frame())
    assert set(valid.index) == {0, 1}
    assert set(rejected.index) == {2, 3, 4, 5, 6}


def test_each_rejection_has_the_right_reason():
    _, rejected = validate_prices(make_frame())
    assert "high < low" in rejected.loc[2, "reason"]
    assert "negative value" in rejected.loc[3, "reason"]
    assert "missing close" in rejected.loc[4, "reason"]
    assert "bad date" in rejected.loc[5, "reason"]
    assert "duplicate" in rejected.loc[6, "reason"]


def test_first_duplicate_is_kept_unchanged():
    valid, _ = validate_prices(make_frame())
    assert valid.loc[0, "close"] == 102      # not overwritten by the duplicate's 150


def test_missing_close_prices_are_never_invented():
    valid, _ = validate_prices(make_frame())
    assert valid["close"].notna().all()
    assert len(valid) == 2


def test_missing_required_column_raises():
    with pytest.raises(ValueError):
        validate_prices(make_frame().drop(columns=["volume"]))
