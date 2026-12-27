"""«Сеть» по цене: пробой и сорвавшийся возврат у вчерашних максимума и минимума — docs/prereg/2026-12-27-net.md.

    python3 tester/tools/net_lab.py --cache combo.pkl [--count | --selftest]     (cache — pattern_combo.py --cache)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402
from stretch_index import stretch  # noqa: E402
from structure import htf_on  # noqa: E402

TFS = (60, 5, 15, 30)
HZ = (1, 4, 12, 24)
RULES = ("линия", "сеть")
DAYS = ("сутки", "сессия NY")
NPERM, NRUN, NB, SEED = 5000, 2000, 5000, 20261227
NAME = {60: "H1", 5: "M5", 15: "M15", 30: "M30"}


def sessions(t, kind):
    """Номер торгового дня каждой минуты (−1 — вне окна). Сутки UTC: воскресенье относится к понедельнику."""
    T = pd.DatetimeIndex(t)
    if kind == "сутки":
        d = T.normalize() + pd.to_timedelta((T.dayofweek == 6).astype(int), unit="D")
        return d.to_numpy(), np.ones(len(T), bool)
    ny = T.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    m = ny.hour * 60 + ny.minute
    return ny.normalize().to_numpy(), np.asarray((m >= 570) & (m < 960) & (ny.dayofweek < 5))


def events(m1, tf, kind):
    """События по закрытым барам: время решения (закрытие бара), сторона, правило, уровень, конец дня."""
    t = m1.index.to_numpy(); day, ins = sessions(t, kind)
    x = m1[ins]; d = day[ins]
    g = x.groupby(d); hl = pd.DataFrame(dict(h=g.high.max(), l=g.low.min(), n=g.size()))
    hl = hl[hl.n >= 300]                                              # неполные дни уровня не дают
    b = x.groupby([d, x.index.floor(f"{tf}min")]).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    out = []
    days = hl.index.to_numpy(); step = np.timedelta64(tf, "m")
    lv0 = b.index.get_level_values(0).to_numpy(); bt = b.index.get_level_values(1).to_numpy()
    H, Lw, C = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()
    first = np.searchsorted(lv0, days); last = np.searchsorted(lv0, days, side="right")
    for q in range(1, len(days)):
        if days[q] - days[q - 1] > np.timedelta64(5, "D"):
            continue
        a, z = first[q], last[q]
        for s, L0, ext in ((-1, hl.l.iloc[q - 1], Lw), (1, hl.h.iloc[q - 1], H)):
            c = s * (C[a:z] - L0)                                     # > 0 — закрытие за уровнем
            k = np.flatnonzero(c > 0)
            if not len(k):
                continue
            k = k[0]; out.append((bt[a + k] + step, s, 0, L0, q))
            r = np.flatnonzero(c[k + 1:] < 0)                         # возврат: закрытие обратно
            if not len(r):
                continue
            r = k + 1 + r[0]; edge = ext[a + r]                       # край свечи возврата со стороны пробоя
            w = np.flatnonzero(s * (C[a + r + 1:z] - edge) > 0)
            if len(w):
                out.append((bt[a + r + 1 + w[0]] + step, s, 1, L0, q))
    e = pd.DataFrame(out, columns=["te", "d", "rule", "lvl", "q"]).sort_values("te", kind="stable").reset_index(drop=True)
    return e, bt + step, C


class Ctx:
    def __init__(self, h1, m1):
        self.F = F = S.Frame(h1, "H1"); self.m1 = m1; self.t = m1.index.to_numpy()
        self.d1 = htf_on(F, S.resample(h1, "1D"), "1D", 5); self.atr = F.atr(14); self.Ft = F.t.to_numpy()
        self.o, self.c = m1.open.to_numpy(), m1.close.to_numpy()

    def at(self, te):
        """Контекст на момент входа: бар H1 внутри, последний закрытый H1, D1, ATR, ячейка год × час × D1."""
        kb = np.searchsorted(self.Ft, te, side="right") - 1; j = np.maximum(kb - 1, 0)
        T = pd.DatetimeIndex(te); d1 = self.d1[j]
        return kb, d1, self.atr[j], T.year.to_numpy() * 1000 + T.hour.to_numpy() * 10 + d1 + 1

    def fwd(self, te):
        kb, _, atr, _ = self.at(te); n = len(self.t)
        f = np.minimum(np.searchsorted(self.t, te), n - 1); ok0 = (self.t[f] - te) < np.timedelta64(5, "m")
        R = np.full((len(te), len(HZ)), np.nan)
        for i, h in enumerate(HZ):
            k = kb + h; ok = ok0 & (kb >= 15) & (k < len(self.Ft)) & np.isfinite(atr)
            end = self.Ft[np.minimum(k, len(self.Ft) - 1)] + (te - self.Ft[np.maximum(kb, 0)])
            e = np.searchsorted(self.t, end) - 1
            R[ok, i] = ((self.c[np.maximum(e, 0)] - self.o[f]) / atr)[ok]
        return R


def _run(a):
    s, e = a; G = PC.G
    f, d, sd, last = (x[s:e] for x in (G["f"], G["d"], G["sd"], G["last"]))
    return P.Windows(*G["m1"], f, d, int(last.max()) + 1).run(sd, last, None, None)


def trade(X, te, d, end=None):
    """Стоп 3 ATR H1, выход через 24 часа или в момент end (если раньше); одна позиция."""
    t = X.t; kb, _, atr, _ = X.at(te)
    k = np.minimum(kb + PC.N, len(X.Ft) - 1); e24 = X.Ft[k] + (te - X.Ft[kb])
    f = np.minimum(np.searchsorted(t, te), len(t) - 2)
    ok = (kb >= 15) & (kb + PC.N < len(X.Ft)) & ((t[f] - te) < np.timedelta64(5, "m")) & np.isfinite(atr)
    if end is not None:
        e24 = np.minimum(e24, end)
    last = np.searchsorted(t, e24) - 1 - f; ok &= (last >= 0) & (last < 3000)
    f, d, last, sd, te = f[ok], d[ok], last[ok], np.maximum(PC.MULT * atr[ok], P.MIN_STOP), te[ok]
    m = X.m1; PC.G.update(f=f, d=d, sd=sd, last=last, m1=(t, *(m[x].to_numpy() for x in ("open", "high", "low", "close")), X.nights))
    with Pool(4) as p:
        r = p.map(_run, [(a, min(a + 200, len(f))) for a in range(0, len(f), 200)])
    R = np.concatenate([x[0] for x in r]); K = np.concatenate([x[1] for x in r]); s = P.one_position(f, f + K)
    b = pd.DataFrame(dict(te=te[s], d=d[s], R=R[s])); b["y"] = pd.DatetimeIndex(b.te).year
    b["mo"] = b.y * 12 + pd.DatetimeIndex(b.te).month
    return b[b.y >= 2017].reset_index(drop=True)


def selftest():
    rng = np.random.default_rng(1); i = pd.date_range("2024-01-01", periods=30000, freq="min"); i = i[i.dayofweek != 5]
    c = 2000 + np.cumsum(rng.normal(0, .3, len(i))); o = np.r_[c[0], c[:-1]]
    m = pd.DataFrame(dict(open=o, high=np.maximum(o, c) + .1, low=np.minimum(o, c) - .1, close=c), index=i)
    for kind in DAYS:
        for tf in TFS:
            full, _, _ = events(m, tf, kind); assert len(full) > 5
            for cut in (12000, 20005, 25555):
                T = m.index[cut]; p, _, _ = events(m[m.index < T], tf, kind)
                a = full[full.te <= T][["te", "d", "rule"]].reset_index(drop=True)
                b = p[p.te <= T][["te", "d", "rule"]].reset_index(drop=True)
                assert a.equals(b), (kind, tf, cut)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache"); ap.add_argument("--count", action="store_true")
    ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        return selftest()
    h1, m1 = pd.read_pickle(a.cache); X = Ctx(h1, m1); X.nights = P.nights_of(m1.index); F = X.F
    E = {(k, tf): events(m1, tf, k) for tf in TFS for k in DAYS}
    y0 = np.datetime64("2017-01-01")
    if a.count:
        for (k, tf), (e, _, _) in E.items():
            z = e[e.te >= y0]; d1 = X.at(z.te.to_numpy())[1]; q = z.d.to_numpy() == d1; r = z.rule.to_numpy()
            print(f"{NAME[tf]:4s}{k:10s} линия {(r == 0).sum():5d} (по D1 {((r == 0) & q).sum()}), сеть {(r == 1).sum():5d} (по D1 {((r == 1) & q).sum()})")
        return
    rng = np.random.default_rng(SEED)
    # эталон: все входы каждые 15 минут, ячейка год × час × D1
    gt = np.unique(m1.index[m1.index >= y0].floor("15min").to_numpy()); gf = X.fwd(gt); gc = X.at(gt)[3]
    base = pd.DataFrame(gf).groupby(gc).mean()
    um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); rows, M = [], []
    for tf in TFS:
        for k in DAYS:
            e = E[k, tf][0]; e = e[e.te >= y0]; te, d = e.te.to_numpy(), e.d.to_numpy()
            _, d1, _, cell = X.at(te); ex = d[:, None] * (X.fwd(te) - base.reindex(cell).to_numpy())
            T = pd.DatetimeIndex(te); mo = T.year.to_numpy() * 12 + T.month.to_numpy(); old = T.year.to_numpy() < 2023
            for r, rn in enumerate(RULES):
                for mode in ("все", "по D1"):
                    for i, h in enumerate(HZ):
                        z = (e.rule.to_numpy() == r) & ((d1 == d) | (mode == "все")) & np.isfinite(ex[:, i]); v = ex[z, i]
                        M.append(np.bincount(mo[z] - um[0], v, len(um)))
                        rows.append(dict(tf=NAME[tf], day=k, rule=rn, mode=mode, h=h, n=len(v), edge=v.mean(),
                                         e1722=v[old[z]].mean(), e2326=v[~old[z]].mean()))
    M = np.array(M); sd = np.sqrt((M ** 2).sum(1)); T = M.sum(1) / sd
    mx = np.abs(rng.choice([-1, 1], (NPERM, len(um))) @ M.T / sd).max(1)
    df = pd.DataFrame(rows); df["t"] = T; df["p"] = [(np.sum(mx >= abs(x)) + 1) / (NPERM + 1) for x in T]
    os.makedirs("tester/results/pattern-data", exist_ok=True); df.to_csv("tester/results/pattern-data/net-lab.csv", index=False)
    print(f"## 1. Мера без торговли: {len(df)} тестов, порог |t| {np.quantile(mx, .95):.2f}, издержки ≈ {.25 / np.nanmedian(X.atr):.3f} ATR")
    w = df[df.h.isin([4, 24])].pivot_table(index=["tf", "day", "rule", "mode"], columns="h", values=["n", "edge", "e1722", "e2326", "t", "p"], sort=False)
    pd.set_option("display.width", 220); print(w.round(2).to_string())
    print("лучшие по |t|:"); print(df.reindex(df.t.abs().sort_values(ascending=False).index).head(6).round(3).to_string(index=False))

    print("\n## 2. Торговля сама по себе, по D1: стоп 3 ATR H1")
    g15 = PC.Grid(m1, F, S.resample(m1, "15min").dropna(), X.d1); books, lab = [], []
    for tf in TFS:
        for k in DAYS:
            e, bt, C = E[k, tf]; e = e[e.te >= y0]; q = X.at(e.te.to_numpy())[1] == e.d.to_numpy(); e = e[q]
            for r, rn in enumerate(RULES):
                z = e[e.rule == r]; te, d, lv = z.te.to_numpy(), z.d.to_numpy(), z.lvl.to_numpy()
                p = np.searchsorted(bt, te, side="right"); end = np.full(len(te), np.datetime64("2100-01-01", "ns"))
                for i in range(len(te)):                               # закрытие обратно за линию — отмена
                    j = np.flatnonzero(d[i] * (C[p[i]:p[i] + 24 * 60 // tf] - lv[i]) < 0)
                    if len(j):
                        end[i] = bt[p[i] + j[0]]
                for x, en in (("24 ч", None), ("отмена", end)):
                    books.append(trade(X, te, d, en)); lab.append((f"{NAME[tf]} {k}, {rn}, {x}", x))
    Z, ob, u = [], [], []
    for b, (n, x) in zip(books, lab):
        if x == "24 ч":                                               # против случайных входов на сетке M15
            i = np.minimum(np.searchsorted(g15.te, b.te.to_numpy()), len(g15.te) - 1)
            v = g15.random(pd.DataFrame(dict(i=i, d=b.d, R=b.R)), rng); Z.append((v - v.mean()) / v.std()); ob.append((b.R.mean() - v.mean()) / v.std())
        else:                                                         # против нуля: знаки месяцев
            m = b.groupby("mo").R.sum().to_numpy(); s = np.sqrt((m ** 2).sum())
            Z.append(rng.choice([-1, 1], (NRUN, len(m))) @ m / s); ob.append(m.sum() / s)
    mx = np.max(Z, 0)
    for b, (n, x), z, o in zip(books, lab, Z, ob):
        PC.line(n, PC.stat(b), (np.sum(mx >= o) + 1) / (NRUN + 1))

    print("\n## 3. Вместе с Alchemist (сутки, H1)")
    up, dn = S.h4_filter(h1, F); raw = S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20))
    al = np.array([i for i, d in raw if d == 1 and X.d1[i - 1] == 1]); at = X.Ft[al]
    ir = stretch(F)[1][al - 1] < .75
    e = E["сутки", 60][0]; et, ed, er = e.te.to_numpy(), e.d.to_numpy(), e.rule.to_numpy()

    def last(m, hours=24):
        """Сторона последнего события из m за hours часов торговли до входа (0 — не было)."""
        t, d = et[m], ed[m]; j = np.searchsorted(t, at, side="right") - 1
        fresh = (j >= 0) & (np.searchsorted(X.Ft, at) - np.searchsorted(X.Ft, t[np.maximum(j, 0)]) <= hours)
        return np.where(fresh, d[np.maximum(j, 0)], 0)
    one = np.ones(len(al), int); A = trade(X, at, one); PC.line("Alchemist", PC.stat(A)); PC.line("Alchemist + растянутость", PC.stat(trade(X, at[ir], one[ir])))
    g1 = PC.Grid(m1, F, h1, X.d1)
    V = [("подтверждение: последнее событие вверх", last(er >= 0) == 1), ("запрет: порвана сеть вниз", last(er == 1) != -1)]
    Z, ob = [], []
    for n, k in V:
        real = g1.book(al[k], one[k]).R.mean(); z = np.array([g1.book(al[rng.permutation(k)], one[k]).R.mean() for _ in range(NRUN)])
        Z.append((z - z.mean()) / z.std()); ob.append((real - z.mean()) / z.std())
    mx = np.max(Z, 0)
    for (n, k), o in zip(V, ob):
        PC.line(n, PC.stat(trade(X, at[k], one[k])), (np.sum(mx >= o) + 1) / (NRUN + 1)); PC.line("   отброшенные", PC.stat(trade(X, at[~k], one[~k])))
        PC.line("   то же + растянутость", PC.stat(trade(X, at[k & ir], one[k & ir])))
    N_ = books[lab.index(("H1 сутки, сеть, 24 ч", "24 ч"))]
    two = pd.concat([A, N_]).sort_values("te"); s = PC.stat(two, .5); PC.line("два бота: Alchemist + сеть, по 0.5 %", s)

    def mon(b, w=1.):
        return np.bincount(b.mo - um[0], b.R * w, len(um))
    sh = lambda m: m.mean(-1) / m.std(-1) * np.sqrt(12)
    ma, mt = mon(A), mon(two, .5); st = rng.integers(0, len(um), (NB, len(um) // 3 + 1))
    ix = ((st[:, :, None] + np.arange(3)) % len(um)).reshape(NB, -1)[:, :len(um)]; df_ = sh(mt[ix]) - sh(ma[ix])
    print(f"Шарп: Alchemist {sh(ma):.2f}, пара {sh(mt):.2f}; доля бутстрэпов, где пара не лучше: {np.mean(df_ <= 0):.3f}; связь по месяцам {np.corrcoef(ma, mon(N_))[0, 1]:.2f}")


if __name__ == "__main__":
    main()
