"""Идея 4: четверти дня по 6 часов Нью-Йорка, снятие края прошлой четверти — docs/prereg/2026-12-30-quarters.md.

    python3 tester/tools/quarters.py --m1 ic.pkl --exness ex.pkl [--count | --selftest]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import early_exit as E  # noqa: E402
import idea_common as C  # noqa: E402
import param_sweep as P  # noqa: E402
import three_locks as T  # noqa: E402

COST, MINBAR, NRUN, NPERM, SEED = .17, 200, 1000, 5000, 20270105
HOR = (1, 4, 12, 24)
GROUPS = ("все", "Q1 → Q2", "Q2 → Q3", "Q3 → Q4", "Q4 → Q1")
VARS = ("разворот", "продолжение", "разворот, нужная сторона 00:00")      # главный — первый
G = {}


def quarters(m1):
    """Четверти: 1 — 18–00, 2 — 00–06, 3 — 06–12, 4 — 12–17 Нью-Йорка. Строка: торговый день, номер, цены, минут, время закрытия (UTC; у четвёртой — 18:00, открытие следующей)."""
    day, hr = T.tday(m1.index); k = ((hr + 6) % 24) // 6 + 1; g = m1.groupby([day, k], sort=True)
    b = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.size())).reset_index(names=["day", "k"])
    ny = b.day + pd.to_timedelta((b.k - 1) * 6, unit="h"); b["te"] = ny.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None); return b


def signals(b):
    """C2 сняла один край C1 и закрылась внутри C1. d — сторона разворота. Обе стороны сняты — сделки нет. Пятничная четвёртая четверть не торгуется: рынок закрыт."""
    p = b.shift(); seq = ((b.k > 1) & (p.day == b.day) & (p.k == b.k - 1)) | ((b.k == 1) & (p.k == 4) & (b.day - p.day <= pd.Timedelta("4D")))
    up, dn = b.h > p.h, b.l < p.l; w = seq & (b.n >= MINBAR) & (p.n >= MINBAR) & (up != dn) & (b.c < p.h) & (b.c > p.l) & ~((b.k == 4) & (b.day.dt.dayofweek == 4)) & (b.te >= C.Y0)
    mid = b[b.k == 2].set_index("day").o; e = b[w].copy(); e["d"] = np.where(up[w], -1, 1); e["mid"] = np.where(e.k > 1, e.day.map(mid), np.nan)   # у Q1 цены 00:00 своего дня ещё нет
    e["side"] = e.d * (e.mid - e.c) > 0; return e[["te", "d", "k", "side"]].reset_index(drop=True)


def drift(D, te):
    """Ход цены через 1, 4, 12, 24 рабочих часа от входа, в ATR H1."""
    kb = D.X.at(te)[0]; f, last, _, atr, cell = D.window(te); o = D.px[0]; n = len(D.Ft); r = []
    for h in HOR:
        j = np.searchsorted(D.t, D.Ft[np.minimum(kb + h, n - 1)] + (te - D.Ft[np.maximum(kb, 0)])); r.append((o[np.minimum(j, len(o) - 1)] - o[f]) / atr)
    r = np.array(r).T; r[last < 0] = np.nan; return r, cell


def _pool(a):
    s, i = a; Q, f, last, atr = G["Q"], G["f"], G["last"], G["atr"]; return C.sim(Q, f[i], np.full(len(i), s), np.maximum(3 * atr[i], P.MIN_STOP), last[i], COST, es=E.esd(1., atr[i]), ew=360)[0]


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = C.minutes(a.m1); D = T.Data(m1); b = quarters(m1); e = signals(b); te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); f, last, _, atr, cell = D.window(te)
    if a.selftest:
        C.check_sim(D, te, d, f, last, atr); rng = np.random.default_rng(3); n = 0
        for cut in rng.integers(len(m1) // 3, len(m1), 5):
            X = D.t[cut]; x = signals(quarters(m1.iloc[:cut])); w, v = e[e.te <= X - pd.Timedelta("2h")], x[x.te <= X - pd.Timedelta("2h")]; assert w.reset_index(drop=True).equals(v.reset_index(drop=True)); n += len(w)
        ny = m1.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); hi, lo, c = (m1[x].to_numpy() for x in ("high", "low", "close")); ok = 0
        for i in rng.choice(len(e), 150, replace=False):                                       # простым счётом по часам Нью-Йорка
            t, k, s = pd.Timestamp(te[i]).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None), e.k[i], d[i]; end = t; st = t - pd.Timedelta("6h"); pe = st if k > 1 else ny[ny.searchsorted(st) - 1] + pd.Timedelta("1min"); pst = st - pd.Timedelta("6h") if k > 1 else pe.normalize() + pd.Timedelta("12h")
            q = slice(*ny.searchsorted([st, end])); p = slice(*ny.searchsorted([pst, pe])); H1, L1, H2, L2, K = hi[p].max(), lo[p].min(), hi[q].max(), lo[q].min(), c[q][-1]; assert L1 < K < H1 and ((H2 > H1 and L2 >= L1 and s == -1) or (L2 < L1 and H2 <= H1 and s == 1)), (t, k); ok += 1
        r, _ = drift(D, te); i = np.flatnonzero(np.isfinite(r[:, 0]))[::11]; assert np.allclose(r[i, 0], [(D.px[0][np.searchsorted(D.t, te[z] + np.timedelta64(1, "h"))] - D.px[0][f[z]]) / atr[z] for z in i])
        return print("без заглядывания вперёд:", n, "сигналов; простым счётом:", ok, "; ход за час:", len(i))
    ok = last >= 0; k = e.k.to_numpy()
    if a.count:
        return print("четвертей", len(b), "| сигналов", int(ok.sum()), "| по парам", {GROUPS[1 + (q - 2) % 4]: int((ok & (k == q)).sum()) for q in (2, 3, 4, 1)}, "| покупок", int((ok & (d == 1)).sum()), "| нужная сторона 00:00", int((ok & e.side).sum()))
    rng = np.random.default_rng(SEED); mo = ((e.te.dt.year - 2017) * 12 + e.te.dt.month - 1).to_numpy()
    # 1. карта: ход в сторону разворота сверх обычного для той же ячейки год × час × D1
    r, _ = drift(D, te); pr = C.pool(D); gt = np.unique(m1.index[m1.index >= C.Y0].floor("15min").to_numpy()).astype("datetime64[ns]"); rp, cp = drift(D, gt); base = pd.DataFrame(rp).groupby(cp).mean(); x = d[:, None] * (r - base.reindex(cell).to_numpy())
    good = np.isfinite(x).all(1); cols = [good & ((k == q) if q else True) for q in (0, 2, 3, 4, 1)]; M = np.array([np.bincount(mo[w], x[w, h], 118) for w in cols for h in range(4)]); sd = np.sqrt((M ** 2).sum(1)); t = M.sum(1) / sd; mx = np.abs(rng.choice([-1, 1], (NPERM, 118)) @ M.T / sd).max(1); early = (e.te.dt.year < 2023).to_numpy()
    print(f"## 1. Ход в сторону разворота сверх обычного, ATR H1 (плюс — разворот, минус — продолжение); порог |t| {np.quantile(mx, 1 - .0125):.2f}")
    for i, (nm, w) in enumerate(zip(GROUPS, cols)):
        print(f"{nm:8s} {int(w.sum()):5d} | " + " | ".join(f"{h} ч {x[w, j].mean():+.3f} ({x[w & early, j].mean():+.3f}/{x[w & ~early, j].mean():+.3f}) t {t[i * 4 + j]:+.2f} p {C.pval(mx, abs(t[i * 4 + j])):.3f}" for j, h in enumerate(HOR)))
    # 2. торговля
    Q = C.prices(m1); G.update(Q=Q, **pr); i = np.flatnonzero(pr["last"] >= 0); parts = np.array_split(i, 40)
    with Pool(4) as p:
        z = p.map(_pool, [(s, y) for s in (1, -1) for y in parts], chunksize=1)
    RP = {s: np.full(len(pr["last"]), np.nan) for s in (1, -1)}; RP[1][i] = np.concatenate(z[:40]); RP[-1][i] = np.concatenate(z[40:])
    stop = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr); ex = C.prices(pd.read_pickle(a.exness)); fe, le = C.on_other(D, te, last, ex); ii = C.draw(pr, cell, NRUN, rng); res = []
    print("\n## 2. Торговля: стоп 1 ATR первые 6 ч, потом 3 ATR, 24 ч")
    for v, nm in enumerate(VARS):
        dd = -d if v == 1 else d; m = e.side.to_numpy() if v == 2 else np.ones(len(e), bool); run = lambda Q_, f_, la, cost, slip=0., swap=None: C.stat(C.book(te, dd, f_, la, *C.sim(Q_, f_, dd, stop, la, cost, es=es, ew=360, slip=slip, swap=swap)[:2], m))
        R, X, _ = C.sim(Q, f, dd, stop, last, COST, es=es, ew=360); bk = C.book(te, dd, f, last, R, X, m); j = bk.i.to_numpy(); u = np.where(dd[j][:, None] == 1, RP[1][ii[j]], RP[-1][ii[j]])
        res.append((nm, C.stat(bk), np.nanmean(u, 0), [run(Q, f, last, .25, .1), run(ex, fe, le, .25), run(Q, f, last, COST, 0., 1.89)]))
    mx = np.max([(v - v.mean()) / v.std() for _, _, v, _ in res], 0)
    for nm, s, v, y in res:
        p = C.pval(mx, (s["R"] - v.mean()) / v.std()); C.line(nm, s, f"\n      случайные входы {v.mean():+.3f} ± {v.std():.3f}, p с поправкой {p:.4f}"); print("      " + "; ".join(f"{q}: {w['total']:+.1f}, отн. {w['rdd']:+.2f}" for q, w in zip(("0.25 и проскальзывание 0.10", "Exness с 2023, 0.25", "своп 1.89"), y)))
        K = [p <= .0125, s["R"] > 0, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, y[0]["total"] > 0 and y[1]["total"] > 0]; print(f"      условия 1–5: {''.join('+' if q else '−' for q in K)} | принято: {all(K)}")


if __name__ == "__main__":
    main()
