"""Кирпичи: 3 входа × 6 фильтров, все сочетания, и макрофильтры для Alchemist — docs/prereg/2026-12-22-macro-bricks.md.

    python3 tester/tools/bricks.py --cache combo.pkl --fx папка_с_D1_валют --fred папка_с_csv_FRED [--count]
(cache собирает pattern_combo.py --cache; FRED: DFII10.csv, VIXCLS.csv)
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import pattern_lab as L  # noqa: E402
import screen as S  # noqa: E402
import spring as SP  # noqa: E402
from stretch_index import stretch  # noqa: E402
from structure import htf_on  # noqa: E402

FILT = ("растянутость", "свип", "окно NY", "доллар", "ставки", "VIX")
ENTR = ("Alchemist", "Возврат M15", "Пружина")
MONTHS = pd.period_range("2017-01", "2026-10", freq="M")
NB, NRUN, SEED = 5000, 2000, 20261222


def macro(fx, fred, days):
    """Знак «за покупку золота» на каждую дату входа (UTC): +1 / −1 / 0 (нет данных). Только уже известные значения."""
    def bars(s):
        d = pd.read_csv(f"{fx}/bars_{s}_D1.csv", usecols=["time", "close"])
        return pd.Series(d.close.to_numpy(), pd.to_datetime(d.time, format="%Y.%m.%d %H:%M").dt.normalize())
    w = dict(EURUSD=-.576, USDJPY=.136, GBPUSD=-.119, USDCHF=.036)      # 87 % веса DXY; знак изменения
    q = pd.concat({s: np.log(bars(s)) for s in w}, axis=1, sort=True).dropna()
    q = q[(q.index < "2026-10-16") & (q.index.dayofweek < 5)]
    dxy = sum(q[s] * v for s, v in w.items())
    usd = -np.sign(dxy.diff(20)).dropna()                       # доллар падает — за золото

    def fr(i):
        d = pd.read_csv(f"{fred}/{i}.csv"); v = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        s = pd.Series(v.to_numpy(), pd.to_datetime(d.iloc[:, 0])).dropna()
        return s[s.index < "2026-10-16"]
    rr = -np.sign(fr("DFII10").diff(20)).dropna()               # реальная ставка падает — за золото
    v = fr("VIXCLS"); vx = np.sign(v - v.rolling(60).median().shift(1)).dropna()   # страх выше обычного — за золото
    out = []
    for s, lag in ((usd, 1), (rr, 2), (vx, 2)):                 # день d известен: валюты — с d+1, FRED — с d+2
        k = np.searchsorted(s.index.to_numpy(), (days - pd.Timedelta(days=lag)).to_numpy(), side="right") - 1
        out.append(np.where(k >= 0, s.to_numpy()[np.maximum(k, 0)], 0))
    return np.column_stack(out)


class Bricks:
    def __init__(self, a):
        h1, m1 = pd.read_pickle(a.cache)
        F = self.F = S.Frame(h1, "H1"); atr = F.atr(14)
        d1 = self.d1 = htf_on(F, S.resample(h1, "1D"), "1D", 5)
        IR = stretch(F)
        sig = L.signals(F.o, F.h, F.l, F.c, atr, F.t.normalize().to_numpy())
        si, sd = sig["sweep"]
        swp = {d: PC.recent((si[sd == d], sd[sd == d]), F.n) != 0 for d in (1, -1)}
        up, dn = S.h4_filter(h1, F)
        raw = S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20))
        al = np.array([i for i, d in raw if d == 1 and d1[i - 1] == 1])
        m15 = S.resample(m1, "15min").dropna()
        s15 = L.signals(*(m15[x].to_numpy() for x in ("open", "high", "low", "close")), S.Frame(m15, "M15").atr(14),
                        m15.index.normalize().to_numpy())
        i = np.r_[s15["breaker"][0], s15["mitigation"][0]]; d = np.r_[s15["breaker"][1], s15["mitigation"][1]]
        m = i + 1 < len(m15); i, d = i[m] + 1, d[m]
        self.g = {} if a.count else {0: PC.Grid(m1, F, h1, d1), 1: PC.Grid(m1, F, m15, d1)}
        kb = np.maximum(np.searchsorted(F.t.to_numpy(), m15.index[i].to_numpy(), side="right") - 2, 0)
        q = d1[kb] == d; i, d, kb = i[q], d[q], kb[q]
        sp = SP.signals(F, d1, IR); self.sp = sp = [s for s in sp if s[0] + 1 < F.n]
        self.nights = P.nights_of(F.t)
        self.e = {0: (al, np.ones(len(al), int), al - 1, F.t[al]), 1: (i, d, kb, m15.index[i]),
                  2: (np.arange(len(sp)), np.array([s[1] for s in sp]), np.array([s[0] for s in sp]),
                      F.t[[s[0] + 1 for s in sp]])}
        self.ok = {}
        for k, (_, d, b, t) in self.e.items():
            ir = np.where(d == 1, IR[1][b], IR[-1][b])
            ny = t.tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()
            mc = macro(a.fx, a.fred, t.normalize()) * d[:, None]
            sw = np.where(d == 1, swp[1][b], swp[-1][b])
            self.ok[k] = np.column_stack([ir < .75, ~sw, (ny >= 7) & (ny < 10), mc > 0])

    def book(self, k, keep):
        x, d, _, _ = self.e[k]
        if k < 2:
            b = self.g[k].book(x[keep], d[keep])
            return pd.DataFrame(dict(t=pd.DatetimeIndex(self.g[k].te[b.i]), R=b.R))
        s = [self.sp[j] for j in np.flatnonzero(keep) if self.F.t[self.sp[j][0]].year >= 2017]
        return SP.trades(self.F, self.nights, s, "B", .25)[0][["t", "R"]] if s else pd.DataFrame(dict(t=[], R=[]))


def mon(b):
    k = pd.DatetimeIndex(b.t)
    return np.bincount(((k.year - 2017) * 12 + k.month - 1).astype(int), b.R, len(MONTHS)) if len(b) else np.zeros(len(MONTHS))


def sh(m):
    s = m.std(0); return np.where(s > 0, m.mean(0) / np.where(s > 0, s, 1), 0) * np.sqrt(12)


def dd(r):
    e = np.r_[0, np.cumsum(r)]; return (np.maximum.accumulate(e) - e).max()


def show(name, b, extra=""):
    b = b.sort_values("t"); r = b.R.to_numpy(float); y = pd.DatetimeIndex(b.t).year; o = np.asarray(y) < 2023
    yr = pd.Series(r).groupby(np.asarray(y)).sum().reindex(range(2017, 2027), fill_value=0); q = dd(r)
    print(f"{name:52s} n={len(r):5d} R={r.mean():+.3f} ({r[o].mean():+.3f} / {r[~o].mean():+.3f}) итог {r.sum():+7.1f} "
          f"просадка {q:5.1f} отн. {r.sum() / q:5.1f} Шарп {sh(mon(b)):.2f} лет+ {(yr > 0).sum()}{extra}")


def main():
    ap = argparse.ArgumentParser()
    for x in ("--cache", "--fx", "--fred"):
        ap.add_argument(x, required=True)
    ap.add_argument("--count", action="store_true"); a = ap.parse_args()
    B = Bricks(a)
    if a.count:
        for k, n in enumerate(ENTR):
            y = B.e[k][3].year >= 2017
            print(n, y.sum(), "| проходят:", dict(zip(FILT, B.ok[k][y].sum(0))), "| все 6:", B.ok[k][y].all(1).sum(),
                  "| ≥4:", (B.ok[k][y].sum(1) >= 4).sum())
        return
    rng = np.random.default_rng(SEED)
    full = {k: np.ones(len(B.ok[k]), bool) for k in B.ok}
    base = B.book(0, full[0])
    print("## Кирпичи-входы без фильтров")
    for k, n in enumerate(ENTR):
        show(n, B.book(k, full[k]))

    print("\n## Часть 1. Макрофильтры для Alchemist")
    mc = B.ok[0][:, 3:]; tests = [("доллар падает", mc[:, 0]), ("реальная ставка падает", mc[:, 1]),
                                 ("VIX выше обычного", mc[:, 2]), ("не меньше 2 из 3", mc.sum(1) >= 2)]
    Z, ob = [], []
    for n, k in tests:
        show(n, B.book(0, k)); show("   отброшенные", B.book(0, ~k))
        real = B.book(0, k).R.mean(); z = np.empty(NRUN)
        for q in range(NRUN):
            z[q] = B.g[0].book(B.e[0][0][rng.permutation(k)], np.ones(k.sum(), int)).R.mean()
        Z.append((z - z.mean()) / z.std()); ob.append((real - z.mean()) / z.std())
    mx = np.max(Z, 0)
    for (n, _), z, o in zip(tests, Z, ob):
        print(f"   {n}: p={(np.sum(z >= o) + 1) / (NRUN + 1):.3f}, с поправкой {(np.sum(mx >= o) + 1) / (NRUN + 1):.3f}")

    print("\n## Часть 2. Все сочетания кирпичей")
    sets = [("И", c) for r in range(7) for c in itertools.combinations(range(6), r)] + [("≥", k) for k in range(2, 6)]
    bk, cnt = {}, {}
    for s in sets:
        for k in range(3):
            o = B.ok[k]
            keep = o[:, list(s[1])].all(1) if s[0] == "И" else o.sum(1) >= s[1]
            b = B.book(k, keep); bk[s, k] = b
    ens = [c for r in (1, 2, 3) for c in itertools.combinations(range(3), r)]
    combos = [(e, s) for e in ens for s in sets]
    mb = {q: mon(b) for q, b in bk.items()}
    M = np.column_stack([sum(mb[s, k] for k in e) for e, s in combos])
    C = np.column_stack([sum(np.bincount(((pd.DatetimeIndex(bk[s, k].t).year - 2017) * 12 + pd.DatetimeIndex(bk[s, k].t).month - 1)
                                         .astype(int), minlength=len(MONTHS)) if len(bk[s, k]) else np.zeros(len(MONTHS))
                             for k in e) for e, s in combos])
    ok = C.sum(0) >= 100
    m0 = mon(base); s0 = sh(m0); sc = np.where(ok, sh(M), -9)

    def nm(c):
        e, s = c
        f = "без фильтров" if s == ("И", ()) else (" + ".join(FILT[x] for x in s[1]) if s[0] == "И" else f"не меньше {s[1]} из 6")
        return " + ".join(ENTR[x] for x in e) + " | " + f

    def both(c):
        return pd.concat([bk[c[1], k] for k in c[0]])
    print(f"сочетаний {len(combos)}, из них с ≥100 сделками {ok.sum()}; база Шарп {s0:.2f}")
    T = len(m0); st = rng.integers(0, T, (NB, T // 3 + 1))
    ix = ((st[:, :, None] + np.arange(3)) % T).reshape(NB, -1)[:, :T]
    Ms, d0 = M[:, ok], sc[ok] - s0
    mxd = np.array([(sh(Ms[i]) - sh(m0[i]) - d0).max() for i in ix])
    top = np.argsort(-sc)[:12]
    for j in top:
        show(nm(combos[j]), both(combos[j]), f" | p с поправкой на перебор {(np.sum(mxd >= sc[j] - s0) + 1) / (NB + 1):.3f}")
    print("\nВклад кирпича (средний Шарп с ним минус без него, все сочетания «И»):")
    for x in range(6):
        p = [(combos.index((e, ("И", tuple(sorted(s[1] + (x,)))))), combos.index((e, s))) for e, s in combos
             if s[0] == "И" and x not in s[1]]
        p = [(u, v) for u, v in p if ok[u] and ok[v]]
        df = [sc[u] - sc[v] for u, v in p]; print(f"   {FILT[x]:14s} {np.mean(df):+.2f} (лучше в {np.mean(np.array(df) > 0):.1%} из {len(p)} пар)")
    for x in range(3):
        p = [(combos.index((tuple(sorted(e + (x,))), s)), combos.index((e, s))) for e, s in combos if x not in e]
        p = [(u, v) for u, v in p if ok[u] and ok[v]]
        df = [sc[u] - sc[v] for u, v in p]; print(f"   вход {ENTR[x]:12s} {np.mean(df):+.2f} (лучше в {np.mean(np.array(df) > 0):.1%} из {len(p)} пар)")
    print("\nЧисло фильтров «И» у Alchemist → средний Шарп, итог, сделок:")
    for r in range(7):
        j = [i for i, (e, s) in enumerate(combos) if e == (0,) and s[0] == "И" and len(s[1]) == r]
        print(f"   {r}: {np.mean([sh(M[:, i]) for i in j]):.2f}, {np.mean(M[:, j].sum(0)):+.0f}R, {np.mean(C[:, j].sum(0)):.0f}")
    print("\nПодбор по ходу: лучшее сочетание за 36 месяцев → следующий год")
    w, wb = [], []
    for Y in range(2020, 2027):
        e = (Y - 2017) * 12; tr = slice(e - 36, e); te = (pd.DatetimeIndex([str(Y), str(Y + 1)]))
        c = np.where(C[tr].sum(0) >= 30, sh(M[tr]), -9); j = int(np.argmax(c)); b = both(combos[j]); b = b[(b.t >= te[0]) & (b.t < te[1])]
        z = base[(base.t >= te[0]) & (base.t < te[1])]; w.append(b); wb.append(z)
        print(f"   {Y}: {nm(combos[j])}: {b.R.sum():+.1f}R ({len(b)}), Alchemist {z.R.sum():+.1f}R")
    show("подбор по ходу 2020–2026", pd.concat(w)); show("Alchemist 2020–2026", pd.concat(wb))
    s2 = [sh(mon(pd.concat(q))[36:]) for q in (w, wb)]; print(f"Шарп 2020–2026: подбор {s2[0]:.2f}, Alchemist {s2[1]:.2f}")


if __name__ == "__main__":
    main()
