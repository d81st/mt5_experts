"""Проверка: направление D1 и H4 на момент бара не зависит от будущих баров. Запуск: python3 tester/tools/test_no_lookahead.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import screen as S  # noqa: E402
from structure import d1_ema_on, htf_on, structure  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    stub = pd.bdate_range("2014-01-01", "2014-12-31")                   # как в истории Exness: сначала дневные бары
    h = pd.date_range("2015-01-01", "2016-06-30 23:00", freq="h"); h = h[(h.dayofweek < 5) | ((h.dayofweek == 6) & (h.hour >= 22))]
    t = stub.append(h); c = 1500 + np.cumsum(rng.normal(0, 3, len(t))); o = np.r_[c[0], c[:-1]]
    d = pd.DataFrame(dict(open=o, high=np.maximum(o, c) + 1, low=np.minimum(o, c) - 1, close=c), index=t)
    f = {"структура D1": lambda x, F: htf_on(F, S.resample(x, "1D"), "1D", 5), "EMA50 D1": lambda x, F: d1_ema_on(F, S.resample(x, "1D"), 50),
         "H4 EMA50": lambda x, F: np.nan_to_num(S.h4_filter(x, F)[0])}
    for n, g in f.items():
        full = g(d, S.Frame(d, "H1"))
        for k in rng.integers(1000, len(d) - 1, 150):
            x = d.iloc[:k + 1]; assert g(x, S.Frame(x, "H1"))[-1] == full[k], (n, d.index[k])
    D = S.resample(d, "1D"); s = pd.Series(structure(D, 5)[0], D.index + pd.Timedelta("1D"))
    F = S.Frame(d, "H1"); v = htf_on(F, D, "1D", 5)
    for k in rng.integers(1000, len(d), 300):
        assert v[k] == s[s.index <= F.t[k] + pd.Timedelta("1h")].iloc[-1], F.t[k]
    print("без заглядывания вперёд: OK")


if __name__ == "__main__":
    main()
