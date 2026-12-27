"""Устойчивость «линии с отменой» и Alchemist к способу определить направление дня (описательно).

    python3 tester/tools/net_robust.py --cache combo.pkl
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import net_check as NC  # noqa: E402
import net_lab as NL  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402
from structure import d1_ema_on, htf_on  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); a = ap.parse_args()
    h1, m1 = pd.read_pickle(a.cache); X = NL.Ctx(h1, m1); X.nights = P.nights_of(m1.index); F = X.F
    D = S.resample(h1, "1D"); g = h1.resample("1D")
    Dsun = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last()}).dropna()
    dirs = {"структура 5 (база)": htf_on(F, D, "1D", 5), "структура 5, воскресенье отдельно": htf_on(F, Dsun, "1D", 5)}
    dirs.update({f"структура {k}": htf_on(F, D, "1D", k) for k in (3, 4, 6, 7, 10)})
    dirs.update({f"EMA{k} D1": d1_ema_on(F, D, k) for k in (20, 50, 100)})
    dirs["без направления"] = None
    ev = {}
    for tf in (15, 30):
        e, _, _ = NL.events(m1, tf, "сутки"); e = e[(e.te >= np.datetime64("2017-01-01")) & (e.rule == 0)]
        b = S.resample(m1, f"{tf}min").dropna(); te, d, lv = e.te.to_numpy(), e.d.to_numpy(), e.lvl.to_numpy()
        ev[tf] = (te, d, NC.cancel(X, b.index.to_numpy(), b.close.to_numpy(), te, d, lv, tf))
    up, dn = S.h4_filter(h1, F); al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1])
    for n, v in dirs.items():
        for tf in (15, 30):
            te, d, end = ev[tf]; j = np.maximum(np.searchsorted(X.Ft, te, side="right") - 2, 0)
            k = np.ones(len(te), bool) if v is None else v[j] == d
            PC.line(f"линия {NL.NAME[tf]} | {n}", PC.stat(NL.trade(X, te[k], d[k], end[k])))
        k = np.ones(len(al), bool) if v is None else v[al - 1] == 1
        PC.line(f"Alchemist | {n}", PC.stat(NL.trade(X, X.Ft[al[k]], np.ones(k.sum(), int))))


if __name__ == "__main__":
    main()
