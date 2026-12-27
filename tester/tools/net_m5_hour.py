"""«Сеть» M5 по D1, выход через час, цены и спред IC Markets — docs/prereg/2026-12-27-net-m5-hour.md.

    python3 tester/tools/net_m5_hour.py --hist IC_M1_2016_2022.csv --ic IC_M1_2023_2026.csv --cache combo.pkl [--count | --selftest]
(--cache — Exness, собирается pattern_combo.py --cache; нужен для перевода времени IC в UTC и сверки на ценах Exness)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import broker_compare as BC  # noqa: E402
import net_lab as NL  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402

NRUN, NB, SEED = 1000, 10000, 20261228
ADD, COMM = .05, .07              # поправка к минимальному за минуту спреду; комиссия Raw туда-обратно, USD на унцию
Y0 = np.datetime64("2017-01-01")
M = np.timedelta64(1, "m")


def ic_minutes(a, exh):
    """Минутки IC Markets в UTC со спредом."""
    off_h = None; out = []
    for path, lo, hi in ((a.hist, "2016-01-01", "2023-01-01"), (a.ic, "2023-01-01", "2026-10-16")):
        d = BC.load(path); h = S.resample(d[["open", "high", "low", "close"]], "1h").dropna()
        w = BC.weekly_offsets(exh[(exh.index >= h.index[0] - pd.Timedelta("7D")) & (exh.index <= h.index[-1] + pd.Timedelta("7D"))], h)
        dl = pd.Series((w["k"] - w["rule"]).to_numpy(), index=w["week"])
        off = BC.rule_offset(d.index) + dl.reindex(pd.DatetimeIndex(d.index).to_period("W")).fillna(0).to_numpy()
        d = BC.to_utc(d, off); out.append(d[(d.index >= lo) & (d.index < hi)])
    return pd.concat(out)


def signals(m1):
    """«Сеть» M5 (сутки UTC), простым проходом по свечам: время входа, сторона, край сорвавшегося возврата."""
    day = m1.index.normalize() + pd.to_timedelta((m1.index.dayofweek == 6).astype(int), unit="D")
    g = m1.groupby(day); D = pd.DataFrame(dict(h=g.high.max(), l=g.low.min(), n=g.size())); D = D[D.n >= 300]
    b = m1.groupby([day, m1.index.floor("5min")]).agg({"high": "max", "low": "min", "close": "last"})
    out = []; days = list(D.index); byday = dict(list(b.groupby(level=0)))
    for p, q in zip(days[:-1], days[1:]):
        if (q - p).days > 5:
            continue
        x = byday[q]; t = x.index.get_level_values(1); hh, ll, cc = x.high.to_numpy(), x.low.to_numpy(), x.close.to_numpy()
        for s, lv in ((1, D.h[p]), (-1, D.l[p])):
            st = 0
            for i in range(len(cc)):
                if st == 0:
                    st = 1 if s * (cc[i] - lv) > 0 else 0
                elif st == 1:
                    if s * (cc[i] - lv) < 0:
                        st, edge, far = 2, (hh[i] if s == 1 else ll[i]), (ll[i] if s == 1 else hh[i])
                else:
                    far = min(far, ll[i]) if s == 1 else max(far, hh[i])
                    if s * (cc[i] - edge) > 0:
                        out.append(((t[i] + pd.Timedelta("5min")).to_datetime64(), s, far)); break
    e = pd.DataFrame(out, columns=["te", "d", "far"]); e["te"] = e.te.astype("datetime64[ns]")
    return e.sort_values(["te", "d"], kind="stable").reset_index(drop=True)


class Sim:
    def __init__(self, m1, sp, comm):
        self.t = m1.index.to_numpy().astype("datetime64[ns]"); self.o, self.h, self.l, self.c = (m1[x].to_numpy() for x in ("open", "high", "low", "close"))
        self.sp = np.broadcast_to(np.asarray(sp, float), len(self.t)); self.comm = comm

    def run(self, te, d, sd, hold=60):
        """R с издержками; минуты [te, te+hold), стоп sd USD. nan — входа нет."""
        R = np.full(len(te), np.nan); f = np.searchsorted(self.t, te); ok = f < len(self.t); f = np.minimum(f, len(self.t) - 1)
        ok &= ((self.t[f] - te) < 5 * M) & np.isfinite(sd); last = np.searchsorted(self.t, te + hold * M) - 1 - f; ok &= last >= 0
        q = np.flatnonzero(ok)
        for a in range(0, len(q), 100000):
            z = q[a:a + 100000]; k = np.arange(hold); ix = np.minimum(f[z, None] + k, len(self.t) - 1); ins = k <= last[z, None]
            s = d[z, None]; ask = np.where(s == 1, 0., self.sp[ix])                         # выход продажи — по Ask
            e = self.o[f[z]] + np.where(d[z] == 1, self.sp[f[z]], 0.); u = lambda p: s * (p + ask - e[:, None]) / sd[z, None]
            op, wr, cl = u(self.o[ix]), u(np.where(s == 1, self.l[ix], self.h[ix])), u(self.c[ix])
            hit = (wr <= -1) & ins; any_, j = hit.any(1), hit.argmax(1); r = np.arange(len(z))
            R[z] = np.where(any_, np.where(j > 0, np.minimum(op[r, j], -1.), -1.), cl[r, last[z]]) - self.comm / sd[z]
        return R


def book(e, R, hold):
    """Одна позиция за раз."""
    keep, busy = [], np.datetime64("1900-01-01", "ns")
    for i, (t, r) in enumerate(zip(e.te.to_numpy(), R)):
        if np.isfinite(r) and t >= busy:
            keep.append(i); busy = t + hold * M
    b = e.iloc[keep].copy(); b["R"] = R[keep]; T = pd.DatetimeIndex(b.te); b["y"] = T.year; b["mo"] = T.year * 12 + T.month
    return b.reset_index(drop=True)


def selftest(m1, X):
    NL.selftest()
    e = signals(m1); r, _, _ = NL.events(m1, 5, "сутки"); r = r[r.rule == 1].sort_values(["te", "d"], kind="stable").reset_index(drop=True)
    r["te"] = r.te.astype("datetime64[ns]"); assert e[["te", "d"]].equals(r[["te", "d"]]), "сигналы"
    rng = np.random.default_rng(0); i = np.sort(rng.integers(100000, len(m1) - 5000, 4000)); te = X.t[i].astype("datetime64[ns]"); d = rng.choice([-1, 1], len(i)); sd = rng.uniform(1, 8, len(i))
    a = Sim(m1, .25, 0.).run(te, d, sd); last = np.searchsorted(X.t, te + 60 * M) - 1 - i
    w = P.Windows(X.t, *(m1[x].to_numpy() for x in ("open", "high", "low", "close")), np.zeros(len(m1)), i, d, 60); b, _ = w.run(sd, last, None, None)
    assert np.allclose(a, b), "сделки"
    print(f"selftest OK: сигналы совпали ({len(e)}), сделки совпали ({len(a)})")


def main():
    ap = argparse.ArgumentParser()
    for x in ("--hist", "--ic", "--cache"):
        ap.add_argument(x, required=True)
    ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    exh, exm = pd.read_pickle(a.cache); m1 = ic_minutes(a, exh); assert m1.index.max() < P.CUT
    col = ["open", "high", "low", "close"]; h1 = S.resample(m1[col], "1h").dropna(); X = NL.Ctx(h1, m1)
    if a.selftest:
        return selftest(m1, X)
    sg = signals(m1); sg = sg[sg.te >= Y0].reset_index(drop=True); e = sg[X.at(sg.te.to_numpy())[1] == sg.d.to_numpy()].reset_index(drop=True)
    sp = m1.spread.to_numpy() + ADD; atr = X.at(e.te.to_numpy())[2]; te, d = e.te.to_numpy(), e.d.to_numpy()
    f = np.minimum(np.searchsorted(X.t, te), len(X.t) - 1)
    print(f"сигналов {len(sg)}, по D1 {len(e)}; издержки на сделку, USD: медиана {np.median(sp[f]) + COMM:.2f}, 90 % — {np.quantile(sp[f], .9) + COMM:.2f}; "
          f"ATR H1: медиана {np.median(atr):.2f}")
    if a.count:
        return
    ic = Sim(m1, sp, COMM); rng = np.random.default_rng(SEED)
    st = {"стоп 1 ATR (основной)": atr, "стоп 3 ATR": 3 * atr, "стоп за возвратом": d * (X.o[f] - e.far.to_numpy()) + .05 * atr}
    st = {k: np.maximum(v, P.MIN_STOP) for k, v in st.items()}
    B = {k: book(e, ic.run(te, d, v), 60) for k, v in st.items()}
    # случайные входы: та же ячейка год × час × D1, та же сторона, тот же стоп в ATR, те же издержки
    gt = np.unique(m1.index[m1.index >= Y0].floor("5min").to_numpy()).astype("datetime64[ns]"); _, _, ga, gc = X.at(gt)
    pool = pd.Series(np.arange(len(gt))).groupby(gc).apply(np.asarray)
    print("\n## Торговля на IC Markets (спред минуты + 0.05, комиссия 0.07)")
    for k, b in B.items():
        t = b.te.to_numpy(); _, _, at, ce = X.at(t); ratio = pd.Series(st[k], index=pd.MultiIndex.from_arrays([te, d])).reindex(pd.MultiIndex.from_arrays([t, b.d])).to_numpy() / at
        i = np.concatenate([pool[c][rng.integers(0, len(pool[c]), NRUN)] for c in ce])
        r = ic.run(gt[i], np.repeat(b.d.to_numpy(), NRUN), np.maximum(np.repeat(ratio, NRUN) * ga[i], P.MIN_STOP)).reshape(len(b), NRUN); v = np.nanmean(r, 0)
        PC.line(k, PC.stat(b), (np.sum(v >= b.R.mean()) + 1) / (NRUN + 1))
        um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); s, n = (np.bincount(b.mo - um[0], w, len(um)) for w in (b.R, np.ones(len(b))))
        j = rng.integers(0, len(um), (NB, len(um))); q = s[j].sum(1) / n[j].sum(1)
        print(f"      случайные {v.mean():+.3f}; 90 % интервал R: {np.quantile(q, .05):+.3f} … {np.quantile(q, .95):+.3f}; прибыльных {np.mean(b.R > 0):.0%}")
    sd = st["стоп 1 ATR (основной)"]; A = B["стоп 1 ATR (основной)"]
    print("\n## Справочно (стоп 1 ATR)")
    for h in (15, 30, 45, 90, 120, 240):
        PC.line(f"выход через {h} мин", PC.stat(book(e, ic.run(te, d, sd, h), h)))
    for w in (1, 5):
        PC.line(f"вход на {w} мин позже", PC.stat(book(e, ic.run(te + w * M, d, sd), 60)))
    for s, n in ((1, "покупки"), (-1, "продажи")):
        PC.line(n, PC.stat(A[A.d == s]))
    for n, s_, c in (("без издержек", 0., 0.), ("спред как записан + комиссия", m1.spread.to_numpy(), COMM), ("спред 0.25 (как Exness)", .25, 0.)):
        PC.line(n, PC.stat(book(e, Sim(m1, s_, c).run(te, d, sd), 60)))
    g = signals(exm); g = g[g.te >= np.datetime64("2023-01-10")]; Y = NL.Ctx(S.resample(exm[col], "1h").dropna(), exm); _, dd, at, _ = Y.at(g.te.to_numpy()); z = dd == g.d.to_numpy()
    PC.line("цены Exness 2023+, спред 0.25", PC.stat(book(g[z].reset_index(drop=True), Sim(exm, .25, 0.).run(g.te.to_numpy()[z], g.d.to_numpy()[z], np.maximum(at[z], P.MIN_STOP)), 60)))
    # вместе с Alchemist
    X.nights = P.nights_of(m1.index); F = X.F; up, dn = S.h4_filter(h1, F)
    al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1 and X.d1[i - 1] == 1])
    L = NL.trade(X, X.Ft[al], np.ones(len(al), int)); PC.line("Alchemist (IC Markets)", PC.stat(L))
    two = pd.concat([L, A]).sort_values("te"); PC.line("вместе, по 0.5 %", PC.stat(two, .5))
    um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); u, v = (np.bincount(b.mo - um[0], b.R, len(um)) for b in (L, A)); sh = lambda x: x.mean() / x.std() * np.sqrt(12)
    print(f"Шарп: Alchemist {sh(u):.2f}, «сеть» {sh(v):.2f}, вместе {sh(u + v):.2f}; связь по месяцам {np.corrcoef(u, v)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
