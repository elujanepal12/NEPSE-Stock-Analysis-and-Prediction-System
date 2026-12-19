import numpy as np
import pandas as pd

from ml.evaluation.walk_forward import date_walk_forward
from ml.features.build import FEATURES, build_symbol


def make_frame(n=80, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "symbol": "AAA",
        "date": pd.bdate_range("2026-01-01", periods=n),
        "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        "volume": rng.integers(1000, 5000, n),
    })


def test_features_do_not_use_future_data():
    a = make_frame()
    b = a.copy()
    b.loc[60:, "close"] *= 1.5          # change only the future
    b.loc[60:, "volume"] *= 3
    fa, fb = build_symbol(a), build_symbol(b)
    pd.testing.assert_frame_equal(fa.loc[:59, FEATURES], fb.loc[:59, FEATURES])


def test_next_session_target_is_the_following_close():
    a = make_frame()
    f = build_symbol(a)
    expected = (a["close"].shift(-1) / a["close"] - 1)
    np.testing.assert_allclose(f["y_next_ret"].iloc[:-1], expected.iloc[:-1])
    assert np.isnan(f["y_next_ret"].iloc[-1])


def test_trend_target_is_missing_when_the_future_is_unknown():
    f = build_symbol(make_frame())
    assert f["y_trend_5"].iloc[-5:].isna().all()
    assert f["y_trend_5"].iloc[-6] in (0, 1, 2)
    assert f["y_trend_15"].iloc[-15:].isna().all()


def test_walk_forward_keeps_training_before_testing_with_a_gap():
    dates = pd.Series(pd.bdate_range("2026-01-01", periods=100))
    order = {d: i for i, d in enumerate(sorted(dates.unique()))}
    gap = 5
    folds = list(date_walk_forward(dates, initial_days=30, test_days=10, gap=gap))
    assert len(folds) >= 3
    previous_train_size = 0
    for train, test in folds:
        assert train.max() < test.min()
        assert order[test[0]] - order[train[-1]] == gap + 1
        assert len(test) == 10
        assert len(train) > previous_train_size          # expanding window
        previous_train_size = len(train)
