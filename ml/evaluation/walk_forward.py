import numpy as np

def date_walk_forward(dates, initial_days=60, test_days=10, gap=1):
    """Expanding window over calendar dates. gap = target horizon in sessions."""
    d = np.array(sorted(dates.unique()))
    start = initial_days
    while start + gap + test_days <= len(d):
        yield d[:start], d[start + gap : start + gap + test_days]
        start += test_days