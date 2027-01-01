"""Выход из вчерашней зоны объёма после ровного дня, золото H1 (C8) — одно замороженное правило. docs/prereg/2027-01-01-balanced-day-exit-c8.md.

    python3 tester/tools/balanced_exit_c8.py --m1 минутки.pkl|csv --cost 0.17 --swap 0.49 [--from 2017-04-03] [--to 2026-10-16] [--trades сделки.csv] [--selftest]

Минутки: время UTC, open/high/low/close (bid) и число тиков (tv или tick_volume). Данные с 2026-10-16 читаются только с --allow-holdout (docs/oos-protocol.md).
Сигнал — правило 0 из value_area.py без правок плюс место POC; сделка и случайные входы — как у C7 (quiet_c7.py, early_exit.py).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import early_exit as E  # noqa: E402
import param_sweep as P  # noqa: E402
import quiet_c7 as Q  # noqa: E402
import three_locks as T  # noqa: E402
import trapped as TR  # noqa: E402
import value_area as V  # noqa: E402

LOW, HIGH, NRUN, SEED = 1 / 3, 2 / 3, 1000, 20270108      # ровный день: POC строго между третями хода дня


def signals(D):
    """День открылся во вчерашней зоне 70 %, первая H1 закрылась за краем — по ходу; берутся дни, перед которыми POC стоял в средней трети."""
    L = V.levels(D); e = V.signals(D, L); e = e[e.k == 0].reset_index(drop=True); q = e.q.to_numpy().astype(int); hi = np.array([D.px[1][D.a0[i - 1]:D.a1[i - 1]].max() for i in q]); lo = np.array([D.px[2][D.a0[i - 1]:D.a1[i - 1]].min() for i in q])
    r = (L[q, 2] - lo) / (hi - lo); e = e[(r > LOW) & (r < HIGH)]; te = e.te.to_numpy().astype("datetime64[ns]"); f, last, _, atr, cell = D.window(te); return te, e.d.to_numpy().astype(np.int64), f, last, atr, cell


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--cost", type=float, required=True); ap.add_argument("--swap", type=float, required=True); ap.add_argument("--from", dest="a", default="2017-04-03"); ap.add_argument("--to", dest="b", default="2026-10-16")
    ap.add_argument("--trades"); ap.add_argument("--allow-holdout", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args(); P.SWAP = a.swap                  # до первого вызова E.early: numba запоминает число при сборке
    m = Q.read(a.m1, a.allow_holdout); D = T.Data(m); s = signals(D)
    if a.selftest:
        rng = np.random.default_rng(3); n = 0
        for cut in rng.integers(len(m) // 3, len(m), 5):
            z = signals(T.Data(m.iloc[:cut])); lim = D.t[cut] - np.timedelta64(2, "h"); u, w = s[0] < lim, z[0] < lim; assert np.array_equal(s[0][u], z[0][w]) and np.array_equal(s[1][u], z[1][w]) and np.allclose(s[4][u], z[4][w], equal_nan=True); n += u.sum()
        return print("без заглядывания вперёд:", n, "сигналов")
    lo, hi = np.datetime64(a.a), np.datetime64(a.b); w = (s[0] >= lo) & (s[0] < hi); s = tuple(v[w] for v in s); b, _ = Q.play(D, s, a.cost); Q.show("C8: 1 ATR, 6 ч", b); y = b.R.groupby(pd.DatetimeIndex(b.entry).year).sum(); print("      закрыто рано:", f"{b.early.mean():.0%}, лет в плюсе {(y > 0).sum()} из {len(y)}")
    Q.show("C8, проскальзывание 0.10", Q.play(D, s, a.cost, slip=.1)[0])
    if a.trades: b.drop(columns="i").to_csv(a.trades, index=False)
    gt = np.unique(D.m1.index[(D.m1.index >= lo) & (D.m1.index < hi)].floor("15min").to_numpy()).astype("datetime64[ns]"); gf, gl, _, ga, gc = D.window(gt); ok = np.flatnonzero(gl >= 0); pool = pd.Series(ok).groupby(gc[ok]).apply(np.asarray)
    TR.NRUN = NRUN; j = b.i.to_numpy(); ii = TR.draw(pool, s[5][j], np.random.default_rng(SEED)); d = s[1][j]
    r = np.array([np.nanmean(E.early(*D.px, D.nt, gf[k], d, np.maximum(3 * ga[k], P.MIN_STOP), E.esd(1., ga[k]), 360, gl[k], a.cost, 0.)[0]) for k in ii.T])
    print(f"случайные входы (тот же год, час, D1, сторона): {r.mean():+.3f} ± {r.std():.3f}, p = {(np.sum(r >= b.R.mean()) + 1) / (NRUN + 1):.3f}")


if __name__ == "__main__":
    main()
