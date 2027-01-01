"""«Узкий первый час»: первый час сессии уже обычного — идём за выходом из него — docs/prereg/2027-01-01-narrow-hour.md.

    python3 tester/tools/narrow_hour.py --m1 ic.pkl --exness ex.pkl [--count | --selftest]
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

HOURS = (("Нью-Йорк 08:00", "America/New_York", 480), ("Нью-Йорк 09:30", "America/New_York", 570), ("Лондон 08:00", "Europe/London", 480))       # главный — первый
TFS = (60, 15, 5)
NAME = {60: "H1", 15: "M15", 5: "M5"}
COST, SWAP, XCOST, XSWAP, NRUN, SEED = .17, .49, .25, 1.89, 1000, 20270109
USUAL, UMIN, MEM, MMIN, SHARE, STOPH, MINBARS = 20, 10, 250, 60, 1 / 3, 16, 50
G = {}


def boxes(m, tz, start):
    """Первый час сессии по дням: границы, конец (UTC), размах к обычному и порог узости — только по прошлым дням."""
    z = m.index.tz_localize("UTC").tz_convert(tz); k = z.hour * 60 + z.minute; w = (k >= start) & (k < start + 60) & (z.dayofweek < 5); x = m[w]; day = z[w].tz_localize(None).normalize()
    b = x.groupby(day).agg(hi=("high", "max"), lo=("low", "min"), n=("close", "size")); b = b[b.n >= MINBARS]; r = b.hi - b.lo; b["ratio"] = r / r.shift().rolling(USUAL, min_periods=UMIN).median(); b["thr"] = b.ratio.shift().rolling(MEM, min_periods=MMIN).quantile(SHARE)
    b["end"] = (b.index + pd.Timedelta(minutes=start + 60)).tz_localize(tz).tz_convert("UTC").tz_localize(None); b["stop"] = (b.index + pd.Timedelta(hours=STOPH)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None); return b[b.thr.notna()]


def signals(m, tz, start, tf):
    """Первая свеча tf, закрывшаяся за границей после конца часа и не позже 16:00 Нью-Йорка, — вход по ходу."""
    b = boxes(m, tz, start); c = m.close.groupby(m.index.floor(f"{tf}min")).last(); te = (c.index + pd.Timedelta(minutes=tf)).to_numpy(); c = c.to_numpy(); i0 = np.searchsorted(te, b.end.to_numpy(), side="right"); i1 = np.searchsorted(te, b.stop.to_numpy(), side="right"); out = []
    for q, (a, z, hi, lo) in enumerate(zip(i0, i1, b.hi.to_numpy(), b.lo.to_numpy())):
        v = c[a:z]; k = np.flatnonzero((v > hi) | (v < lo))
        if len(k):
            out.append((te[a + k[0]], 1 if v[k[0]] > hi else -1, q))
    e = pd.DataFrame(out, columns=["te", "d", "q"]); e["ratio"] = b.ratio.to_numpy()[e.q]; e["narrow"] = e.ratio <= b.thr.to_numpy()[e.q]; e["day"] = b.index[e.q]; return e[e.te >= C.Y0].drop(columns="q").reset_index(drop=True)


def _pool(a):
    s, i = a; Q, f, last, atr = G["Q"], G["f"], G["last"], G["atr"]; return C.sim(Q, f[i], np.full(len(i), s), np.maximum(3 * atr[i], P.MIN_STOP), last[i], COST, es=E.esd(1., atr[i]), ew=360, swap=SWAP)[0]


def selftest(m, D):
    rng = np.random.default_rng(3); n = 0
    for cut in rng.integers(len(m) // 3, len(m), 4):
        X = m.index[cut]
        for _, tz, st in HOURS:
            for tf in TFS:
                a, b = (signals(y, tz, st, tf) for y in (m, m.iloc[:cut])); a, b = (x[x.te < X - pd.Timedelta("2h")].reset_index(drop=True) for x in (a, b)); pd.testing.assert_frame_equal(a, b); n += len(a)
    k = 0
    for _, tz, st in HOURS:                                    # простая запись правила
        e = signals(m, tz, st, 15)
        for r in e.iloc[rng.choice(np.arange(300, len(e)), 15, replace=False)].itertuples():
            hr = lambda d: (lambda s: m.loc[s:s + pd.Timedelta("59min")])((pd.Timestamp(d) + pd.Timedelta(minutes=st)).tz_localize(tz).tz_convert("UTC").tz_localize(None))
            x = hr(r.day); prev, d = [], r.day
            while len(prev) < USUAL:
                d -= pd.Timedelta("1D"); y = hr(d)
                if d.dayofweek < 5 and len(y) >= MINBARS:
                    prev.append(y.high.max() - y.low.min())
            assert np.isclose((x.high.max() - x.low.min()) / np.median(prev), r.ratio); t = (pd.Timestamp(r.day) + pd.Timedelta(minutes=st + 60)).tz_localize(tz).tz_convert("UTC").tz_localize(None).floor("15min")
            while True:
                y = m.loc[t:t + pd.Timedelta("14min")]; t += pd.Timedelta("15min")
                if len(y) and (y.close.iloc[-1] > x.high.max() or y.close.iloc[-1] < x.low.min()):
                    break
            assert t == r.te and (1 if y.close.iloc[-1] > x.high.max() else -1) == r.d; k += 1
    e = signals(m, *HOURS[0][1:], 60); f, last, _, atr, _ = D.window(e.te.to_numpy().astype("datetime64[ns]")); C.check_sim(D, e.te.to_numpy(), e.d.to_numpy().astype(np.int64), f, last, atr); print("без заглядывания вперёд:", n, "сигналов; простым счётом:", k)


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args(); m = C.minutes(a.m1); D = T.Data(m)
    if a.selftest:
        return selftest(m, D)
    S = {(h[0], tf): signals(m, h[1], h[2], tf) for h in HOURS for tf in TFS}
    if a.count:
        for (h, tf), e in S.items():
            last = D.window(e.te.to_numpy().astype("datetime64[ns]"))[1]; z = e.narrow & (last >= 0); print(f"{h:15s} {NAME[tf]:3s} выходов {int((last >= 0).sum())}, после узкого часа {int(z.sum())} (2017–22 {int((z & (e.te < '2023')).sum())}), покупок {(e.d[z] == 1).mean():.0%}, размах узкого к обычному, медиана {e.ratio[z].median():.2f}")
        return
    rng = np.random.default_rng(SEED); Q = C.prices(m); pr = C.pool(D); G.update(Q=Q, **pr); i = np.flatnonzero(pr["last"] >= 0); parts = np.array_split(i, 40)
    with Pool(4) as p:
        r = p.map(_pool, [(s, x) for s in (1, -1) for x in parts], chunksize=1)
    RP = {s: np.full(len(pr["last"]), np.nan) for s in (1, -1)}; RP[1][i] = np.concatenate(r[:40]); RP[-1][i] = np.concatenate(r[40:]); ex = C.prices(pd.read_pickle(a.exness)); res = []
    import quiet_c7 as Q7; s7 = Q7.signals(D); t7 = pd.Series(s7[1], index=s7[0]); t7 = t7[~t7.index.duplicated()].sort_index()
    for (h, tf), e in S.items():
        te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); f, last, _, atr, cell = D.window(te); sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr); nar = e.narrow.to_numpy(); fe, le = C.on_other(D, te, last, ex)
        run = lambda Q_, f_, la, cost, swap, slip=0.: C.sim(Q_, f_, d, sd, la, cost, es=es, ew=360, slip=slip, swap=swap); bk = lambda z, q, **k: C.book(te, d, q[1], q[2], *run(*q, **k)[:2], z); ic = (Q, f, last, COST, SWAP)
        b, w = bk(nar, ic), bk(~nar, ic); j = b.i.to_numpy(); ii = C.draw(pr, cell[j], NRUN, rng); u = np.nanmean(np.where(d[j][:, None] == 1, RP[1][ii], RP[-1][ii]), 0)
        st = C.stat(bk(nar, (Q, f, last, .25, SWAP), slip=.1)); xx = C.stat(bk(nar, (ex, fe, le, XCOST, XSWAP))); hi = C.stat(bk(nar, (Q, f, last, COST, XSWAP)))
        k = np.searchsorted(t7.index.to_numpy(), te[j], side="right") - 1; near = (k >= 0) & (te[j] - t7.index.to_numpy()[np.maximum(k, 0)] <= np.timedelta64(24, "h")) & (t7.to_numpy()[np.maximum(k, 0)] == d[j])
        res.append(dict(name=f"{h} {NAME[tf]}", b=b, s=C.stat(b), w=C.stat(w), u=u, st=st, xx=xx, hi=hi, near=near))
    mx = np.max([(x["u"] - x["u"].mean()) / x["u"].std() for x in res], 0); rows = []
    for x in res:
        s, u, b = x["s"], x["u"], x["b"]; p = C.pval(mx, (s["R"] - u.mean()) / u.std()); C.line(x["name"], s); K = [p <= .05, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, s["R"] > x["w"]["R"], x["st"]["total"] > 0, x["xx"]["total"] > 0]
        print(f"      случайные входы {u.mean():+.3f} ± {u.std():.3f}, p с поправкой {p:.4f} | не узкий час: {x['w']['n']} сд., {x['w']['R']:+.3f}, {x['w']['total']:+.1f} | жёстко {x['st']['total']:+.1f}; Exness с 2023, своп 1.89: {x['xx']['n']} сд., {x['xx']['total']:+.1f}; IC со свопом 1.89: {x['hi']['total']:+.1f}"
              f" | покупки {b.R[b.d == 1].sum():+.1f}, продажи {b.R[b.d == -1].sum():+.1f} | рядом с тихим местом {x['near'].mean():.0%}: {b.R[x['near']].mean():+.3f}, отдельно {b.R[~x['near']].mean():+.3f}\n      условия 1–6: {''.join('+' if v else '−' for v in K)} | принято: {all(K)}")
        rows.append(dict(name=x["name"], p=p, wide=x["w"]["R"], exness=x["xx"]["total"], hard=x["st"]["total"], ok=all(K), **{k: v for k, v in s.items()}))
    pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "pattern-data", "narrow-hour.csv"), index=False); print("принято:", sum(r["ok"] for r in rows), "из", len(rows))


if __name__ == "__main__":
    main()
