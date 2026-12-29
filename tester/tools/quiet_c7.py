"""Тихое место H1 с ранним выходом (C7) — один вариант, любое окно, список сделок. docs/prereg/2026-12-29-quiet-early-exit-c7.md.

    python3 tester/tools/quiet_c7.py --m1 минутки.pkl|csv --cost 0.17 [--from 2017-04-03] [--to 2026-10-16] [--trades сделки.csv]

Минутки: время UTC, open/high/low/close (bid) и число тиков (tv или tick_volume). Данные с 2026-10-16 читаются только с --allow-holdout
(docs/oos-protocol.md). Прогрев — вся история до --from, сделки только из окна.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import early_exit as E  # noqa: E402
import hidden_liq as HL  # noqa: E402
import param_sweep as P  # noqa: E402
import three_locks as T  # noqa: E402
import trapped as TR  # noqa: E402
import turn_entry as TE  # noqa: E402

STOP1, MINUTES, NRUN, SEED = 1., 360, 1000, 20270101
HOLD = pd.Timestamp("2026-10-16")


def read(path, holdout=False):
    if path.endswith(".pkl"):
        m = pd.read_pickle(path)
    else:
        m = pd.read_csv(path); m.index = pd.to_datetime(m.time, format="%Y.%m.%d %H:%M")
    m = m.rename(columns=dict(tick_volume="tv")); m = m[~m.index.duplicated()].sort_index()[["open", "high", "low", "close", "tv"]]
    return m if holdout else m[m.index < HOLD]


def signals(D):
    e = HL.events(D, 60)[0]; e = e[e.kind == 1].reset_index(drop=True); te = e.te.to_numpy().astype("datetime64[ns]"); f, last, _, atr, cell = D.window(te)
    return te, e.d.to_numpy().astype(np.int64), f, last, atr, cell


def play(D, s, cost, x=STOP1, ew=MINUTES, slip=0.):
    te, d, f, last, atr, _ = s; sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(x, atr) if x else np.full(len(te), 1e9)
    R, X, K = E.early(*D.px, D.nt, f, d, sd, es, ew if x else 0, last, cost, slip); i = TE.pick(f, R, X, last); i = i[np.isfinite(R[i])]
    return pd.DataFrame(dict(i=i, signal=te[i], entry=D.t[f[i]], exit=D.t[X[i]], d=d[i], price=D.px[0][f[i]], atr=atr[i], R=R[i], early=K[i] >= 0)), R


def show(name, b):
    eq = np.r_[0, b.R.cumsum()]; dd = (np.maximum.accumulate(eq) - eq).max(); y = pd.DatetimeIndex(b.entry).year; g, l_ = b.R[b.R > 0].sum(), -b.R[b.R < 0].sum()
    se = b.R.std() / np.sqrt(len(b)); print(f"{name:26s} сделок {len(b):4d}, среднее {b.R.mean():+.3f} ± {se:.3f}, итог {eq[-1]:+.1f}, просадка {dd:.1f}, PF {g / l_:.2f} | покупки {(b.d == 1).sum()}: {b.R[b.d == 1].sum():+.1f}, "
          f"продажи {(b.d == -1).sum()}: {b.R[b.d == -1].sum():+.1f} | " + " ".join(f"{k}:{v:+.0f}" for k, v in b.R.groupby(y).sum().items()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--cost", type=float, required=True); ap.add_argument("--from", dest="a", default="2017-04-03"); ap.add_argument("--to", dest="b", default="2026-10-16")
    ap.add_argument("--trades"); ap.add_argument("--no-random", action="store_true"); ap.add_argument("--allow-holdout", action="store_true"); a = ap.parse_args()
    D = T.Data(read(a.m1, a.allow_holdout)); lo, hi = np.datetime64(a.a), np.datetime64(a.b); s = signals(D); w = (s[0] >= lo) & (s[0] < hi); s = tuple(v[w] for v in s)
    b, _ = play(D, s, a.cost); show("C7: 1 ATR, 6 ч", b); print("      закрыто рано:", f"{b.early.mean():.0%}")
    for nm, x, ew, sl in (("стоп 3 ATR", 0, 0, 0.), ("0.75 ATR, 6 ч", .75, 360, 0.), ("1.25 ATR, 6 ч", 1.25, 360, 0.), ("C7, проскальзывание 0.10", 1., 360, .1)):
        show(nm, play(D, s, a.cost, x, ew, sl)[0])
    if a.trades:
        b.drop(columns="i").to_csv(a.trades, index=False)
    if a.no_random:
        return
    gt = np.unique(D.m1.index[(D.m1.index >= lo) & (D.m1.index < hi)].floor("15min").to_numpy()).astype("datetime64[ns]"); gf, gl, _, ga, gc = D.window(gt); ok = np.flatnonzero(gl >= 0); pool = pd.Series(ok).groupby(gc[ok]).apply(np.asarray)
    TR.NRUN = NRUN; j = b.i.to_numpy(); ii = TR.draw(pool, s[5][j], np.random.default_rng(SEED)); d = s[1][j]
    r = np.array([np.nanmean(E.early(*D.px, D.nt, gf[k], d, np.maximum(3 * ga[k], P.MIN_STOP), E.esd(STOP1, ga[k]), MINUTES, gl[k], a.cost, 0.)[0]) for k in ii.T])
    print(f"случайные входы (тот же год, час, D1, сторона): {r.mean():+.3f} ± {r.std():.3f}, p = {(np.sum(r >= b.R.mean()) + 1) / (NRUN + 1):.3f}")


if __name__ == "__main__":
    main()
