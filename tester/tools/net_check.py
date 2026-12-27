"""Строгая перепроверка «линии с отменой» (после прогона net_lab.py, описательно): плацебо, стороны, спред, Alchemist.

    python3 tester/tools/net_check.py --cache combo.pkl --tf 15
Плацебо: случайный вход в тот же год, час, D1 и сторону; воображаемый уровень — на том же расстоянии позади цены (в ATR);
выход тот же — закрытие свечи обратно за уровень, стоп 3 ATR или 24 часа.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import net_lab as NL  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402

RUNS = 400


def cancel(X, bo, bc, te, d, lvl, tf):
    """Момент первого закрытия свечи обратно за уровень (или далёкое будущее)."""
    K = 24 * 60 // tf; end = np.full(len(te), np.datetime64("2100-01-01", "ns")); g = np.searchsorted(bo, te)
    for a in range(0, len(te), 50000):
        z = slice(a, a + 50000); ix = np.minimum(g[z, None] + np.arange(K), len(bc) - 1)
        m = d[z, None] * (bc[ix] - lvl[z, None]) < 0; h = m.any(1); j = m.argmax(1)
        end[z] = np.where(h, bo[ix[np.arange(len(ix)), j]] + np.timedelta64(tf, "m"), end[z])
    return end


def raw(X, te, d, end):
    """R без отбора «одна позиция»; nan — вход невозможен."""
    t = X.t; kb, _, atr, _ = X.at(te); k = np.minimum(kb + PC.N, len(X.Ft) - 1)
    e = np.minimum(X.Ft[k] + (te - X.Ft[kb]), end); f = np.minimum(np.searchsorted(t, te), len(t) - 2)
    last = np.searchsorted(t, e) - 1 - f
    ok = np.flatnonzero((kb >= 15) & (kb + PC.N < len(X.Ft)) & ((t[f] - te) < np.timedelta64(5, "m")) & (last >= 0) & (last < 3000))
    ok = ok[np.argsort(last[ok])]                                      # короткие окна — вместе, так быстрее
    m = X.m1; PC.G.update(f=f[ok], d=d[ok], sd=np.maximum(PC.MULT * atr[ok], P.MIN_STOP), last=last[ok],
                          m1=(t, *(m[x].to_numpy() for x in ("open", "high", "low", "close")), X.nights))
    with Pool(4) as p:
        r = p.map(NL._run, [(a, min(a + 400, len(ok))) for a in range(0, len(ok), 400)], chunksize=8)
    R = np.full(len(te), np.nan); R[ok] = np.concatenate([x[0] for x in r]); return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--tf", type=int, default=15); a = ap.parse_args()
    h1, m1 = pd.read_pickle(a.cache); X = NL.Ctx(h1, m1); X.nights = P.nights_of(m1.index); tf = a.tf
    e, _, _ = NL.events(m1, tf, "сутки"); e = e[(e.te >= np.datetime64("2017-01-01")) & (e.rule == 0)]
    q = X.at(e.te.to_numpy())[1] == e.d.to_numpy(); e = e[q]; te, d, lv = e.te.to_numpy(), e.d.to_numpy(), e.lvl.to_numpy()
    b = S.resample(m1, f"{tf}min").dropna(); bo, bc = b.index.to_numpy(), b.close.to_numpy()
    end = cancel(X, bo, bc, te, d, lv, tf); B = NL.trade(X, te, d, end); PC.line(f"линия {NL.NAME[tf]} с отменой", PC.stat(B))
    for s, n in ((1, "покупки"), (-1, "продажи")):
        PC.line("   " + n, PC.stat(B[B.d == s]))
    old = P.SPREAD
    for sp in (.12, .50):
        P.SPREAD = sp; PC.line(f"   спред {sp:.2f}", PC.stat(NL.trade(X, te, d, end)))
    P.SPREAD = old
    w = B.R.sort_values(ascending=False); print(f"   без 10 лучших сделок: {w.iloc[10:].sum():+.1f}R; прибыльных {np.mean(B.R > 0):.0%}; без 2025–2026: {B[B.y < 2025].R.sum():+.1f}R")
    # плацебо
    rng = np.random.default_rng(1); g = bo[bo >= np.datetime64("2017-01-01")]; gc = X.at(g)[3]
    bt = B.te.to_numpy(); kb, _, atr, cell = X.at(bt); f = np.searchsorted(X.t, bt)
    L = pd.Series(lv, index=pd.MultiIndex.from_arrays([te, d])); lvl = L[~L.index.duplicated()].reindex(pd.MultiIndex.from_arrays([bt, B.d])).to_numpy()
    dist = B.d.to_numpy() * (X.o[f] - lvl) / atr; print(f"   уровень позади цены: медиана {np.median(dist):.2f} ATR")
    pool = {c: g[gc == c] for c in np.unique(cell)}
    pt = np.concatenate([pool[c][rng.integers(0, len(pool[c]), RUNS)] for c in cell]); n = len(B)
    pd_ = np.repeat(B.d.to_numpy(), RUNS); pf = np.minimum(np.searchsorted(X.t, pt), len(X.t) - 1)
    pl = X.o[pf] - pd_ * np.repeat(dist, RUNS) * X.at(pt)[2]
    R = raw(X, pt, pd_, cancel(X, bo, bc, pt, pd_, pl, tf)).reshape(n, RUNS); m = np.nanmean(R, 0); o = B.y.to_numpy() < 2023
    print(f"   ПЛАЦЕБО: R {m.mean():+.3f} ± {m.std():.3f} (2017–22 {np.nanmean(R[o]):+.3f}, 2023–26 {np.nanmean(R[~o]):+.3f}); "
          f"линия {B.R.mean():+.3f}; p={(np.sum(m >= B.R.mean()) + 1) / (RUNS + 1):.3f}")
    # вместе с Alchemist
    F = X.F; up, dn = S.h4_filter(h1, F)
    al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1 and X.d1[i - 1] == 1])
    A = NL.trade(X, X.Ft[al], np.ones(len(al), int)); two = pd.concat([A, B]).sort_values("te")
    PC.line("Alchemist", PC.stat(A)); PC.line("вместе, по 0.5 %", PC.stat(two, .5))
    mo = np.arange(2017 * 12 + 1, 2026 * 12 + 11); v = [np.bincount(x.mo - mo[0], x.R, len(mo)) for x in (A, B)]
    sh = lambda z: z.mean() / z.std() * np.sqrt(12)
    print(f"Шарп: Alchemist {sh(v[0]):.2f}, линия {sh(v[1]):.2f}, вместе {sh(v[0] + v[1]):.2f}; связь по месяцам {np.corrcoef(*v)[0, 1]:.2f}")
    for n_, y in (("2017–22", slice(0, 72)), ("2023–26", slice(72, None))):
        print(f"   {n_}: Alchemist {sh(v[0][y]):.2f}, вместе {sh((v[0] + v[1])[y]):.2f}")


if __name__ == "__main__":
    main()
