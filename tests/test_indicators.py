import numpy as np
import pandas as pd

from ml.features.indicators import macd, rsi, sma


def random_walk(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


def ref_ewm(values, alpha):
    """Independent exponential average: first value starts the average."""
    out, prev = [], None
    for v in values:
        prev = v if prev is None else (1 - alpha) * prev + alpha * v
        out.append(prev)
    return np.array(out)


def test_sma_matches_hand_calculation():
    s = sma(pd.Series(range(1, 31), dtype=float), 20)
    assert s.iloc[:19].isna().all()
    assert s.iloc[19] == 10.5       # mean of 1..20
    assert s.iloc[29] == 20.5       # mean of 11..30


def test_rsi_matches_reference_wilder_calculation():
    close = random_walk()
    d = np.diff(close)
    avg_gain = ref_ewm(np.clip(d, 0, None), 1 / 14)
    avg_loss = ref_ewm(np.clip(-d, 0, None), 1 / 14)
    with np.errstate(divide="ignore"):
        expected = 100 - 100 / (1 + avg_gain / avg_loss)
    got = rsi(pd.Series(close), 14).iloc[1:].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_rsi_stays_between_0_and_100():
    values = rsi(pd.Series(random_walk(300, seed=1)), 14).dropna()
    assert ((values >= 0) & (values <= 100)).all()


def test_rsi_is_100_when_prices_only_rise():
    values = rsi(pd.Series(np.arange(1.0, 60.0)), 14).dropna()
    assert (values == 100).all()


def test_macd_matches_reference_calculation():
    close = random_walk()
    line = ref_ewm(close, 2 / 13) - ref_ewm(close, 2 / 27)
    signal = ref_ewm(line, 2 / 10)
    got_line, got_signal, got_hist = macd(pd.Series(close))
    np.testing.assert_allclose(got_line.to_numpy(), line, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got_signal.to_numpy(), signal, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got_hist.to_numpy(), line - signal, rtol=1e-9, atol=1e-12)
