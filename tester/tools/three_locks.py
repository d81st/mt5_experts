"""«Три замка»: отбой от сильного уровня — сила уровня, остановка цены, время — docs/prereg/2026-12-27-three-locks.md.

    pip install numba
    python3 tester/tools/three_locks.py --m1 ic.pkl [--count | --selftest]
ic.pkl — минутки IC Markets в UTC (net_m5_hour.ic_minutes, DataFrame open high low close spread).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from numba import njit, prange

sys.path.insert(0, os.path.dirname(__file__))
import net_lab as NL  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402
from stretch_index import stretch  # noqa: E402
from structure import pivots  # noqa: E402

TFS = (60, 5, 15, 30)
NAME = {60: "H1", 5: "M5", 15: "M15", 30: "M30"}
TYPES = ("день", "неделя", "круглое", "разворот H4", "цена дня")
CONDS = ("касание", "остановка", "остановка + сила", "остановка + время", "все три")
GOODH = 8                         # «хорошие» часы из 24
NRUN, NFAKE, NPERM, SEED = 300, 100, 500, 20261229
Y0 = np.datetime64("2017-04-03")      # раньше «минутки» IC Markets — часовые бары
SPR = .25


def tday(t):
    """Торговый день 18:00–17:00 Нью-Йорка и час Нью-Йорка."""
    ny = pd.DatetimeIndex(t).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    return (ny + pd.Timedelta("7h")).normalize(), ny.hour.to_numpy()


@njit(parallel=True, cache=False)
def simul(o, h, l, c, nt, f, d, sd, tp, last, sp):
    n = len(f); R = np.full(n, np.nan); X = np.full(n, -1)
    for i in prange(n):
        if last[i] < 0 or not sd[i] > 0:
            continue
        b, s, g = f[i], sd[i], tp[i]; e = o[b] + (sp if d[i] == 1 else 0.); r = np.nan; k = 0
        while True:
            j = b + k
            if d[i] == 1:
                op, dn, up, cl = (o[j] - e) / s, (l[j] - e) / s, (h[j] - e) / s, (c[j] - e) / s
            else:
                op, dn, up, cl = -(o[j] + sp - e) / s, -(h[j] + sp - e) / s, -(l[j] + sp - e) / s, -(c[j] + sp - e) / s
            if k > 0 and op <= -1:
                r = op; break
            if dn <= -1:
                r = -1.; break
            if k > 0 and op >= g:
                r = op; break
            if up >= g:
                r = g; break
            if k == last[i]:
                r = cl; break
            k += 1
        R[i] = r - ((nt[b + k] - nt[b]) * P.SWAP / s if d[i] == 1 else 0.); X[i] = b + k
    return R, X


@njit(cache=False)
def scan(H, L, C, ds, de, zday, zlo, zhi, A, pc):
    """Касания и остановки у зон. Поддержка s=+1, сопротивление s=−1 (цены зеркалятся). Строка: бар, сторона, зона, вид, экстремум, бар экстремума."""
    out = []
    for z in range(len(zday)):
        q = zday[z]; a = A[q]
        for s in (1, -1):
            lo, hi = (zlo[z], zhi[z]) if s == 1 else (-zhi[z], -zlo[z])
            prev = s * pc[q]; run = prev; st = 0; ext = 0.; ei = 0; t0 = 0
            for i in range(ds[q], de[q]):
                hh, ll = (H[i], L[i]) if s == 1 else (-L[i], -H[i]); cc = s * C[i]
                if st == 0:
                    if prev > hi and ll <= hi + .1 * a and run >= hi + .5 * a:
                        st = 1; ext = ll; ei = i; t0 = i
                        if cc >= lo - .25 * a:
                            out.append((i, s, z, 0, s * ext, ei))
                    run = max(run, hh); prev = cc
                    if st == 0:
                        continue
                if cc < lo - .25 * a:
                    break
                if ll < ext:
                    ext = ll; ei = i
                if i - ei >= 3 and cc > hi:
                    out.append((i, s, z, 1, s * ext, ei)); break
                if i - t0 >= 12:
                    break
    return out


class Data:
    def __init__(self, m1):
        self.m1 = m1; self.col = ["open", "high", "low", "close"]; self.t = m1.index.to_numpy().astype("datetime64[ns]")
        self.h1 = S.resample(m1[self.col], "1h").dropna(); self.X = NL.Ctx(self.h1, m1); self.px = tuple(m1[x].to_numpy().astype(float) for x in self.col)
        self.nt = P.nights_of(m1.index); self.Ft = self.X.Ft.astype("datetime64[ns]")
        self.day, self.hr = tday(m1.index); self.build()

    def build(self):
        g = self.m1.groupby(self.day); D = pd.DataFrame(dict(h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.size()))
        self.days = D.index; self.D = D; v = self.day.to_numpy(); u = D.index.to_numpy()
        self.a0, self.a1 = np.searchsorted(v, u), np.searchsorted(v, u, side="right")
        tr = np.maximum(D.h, D.c.shift()) - np.minimum(D.l, D.c.shift()); atrd = tr.rolling(14).mean().shift().to_numpy()
        st = self.t[self.a0]; _, _, atr, _ = self.X.at(st); self.A = atr; self.pc = D.c.shift().to_numpy()
        wk = D.index.to_period("W"); W = D.groupby(wk).agg(h=("h", "max"), l=("l", "min")); W = W.shift().reindex(wk)
        h4 = S.resample(self.h1, "4h").dropna(); P4 = self.piv(h4, "4h"); P1 = self.piv(self.h1, "1h"); c = self.px[3]
        Z = []
        for q in range(20, len(D)):
            a, ad, p = atr[q], atrd[q], self.pc[q]
            if not (np.isfinite(a) and np.isfinite(ad)):
                continue
            lv = []
            if D.n.iloc[q - 1] >= 300:
                lv += [(D.h.iloc[q - 1], 0), (D.l.iloc[q - 1], 0)]
                x = np.floor(c[self.a0[q - 1]:self.a1[q - 1]] / (.1 * a)).astype(np.int64); m = x.min(); lv.append(((np.bincount(x - m).argmax() + m + .5) * .1 * a, 4))
            lv += [(W.h.iloc[q], 1), (W.l.iloc[q], 1)]
            step = next((k for k in (10, 25, 50, 100) if k >= ad), 200); r0 = np.arange(np.ceil((p - 3 * ad) / step), np.floor((p + 3 * ad) / step) + 1) * step
            lv += [(r, 2) for r in r0]
            for (tt, pp), typ in ((P4, 3),):
                i, j = np.searchsorted(tt, st[q] - np.timedelta64(28, "D")), np.searchsorted(tt, st[q], side="right"); lv += [(x, typ) for x in pp[i:j]]
            i, j = np.searchsorted(P1[0], st[q] - np.timedelta64(28, "D")), np.searchsorted(P1[0], st[q], side="right"); r1 = P1[1][i:j]
            lv = sorted((x, k) for x, k in lv if np.isfinite(x) and abs(x - p) <= 3 * ad); i = 0
            while i < len(lv):
                j = i
                while j < len(lv) and lv[j][0] <= lv[i][0] + .25 * a:
                    j += 1
                lo, hi = lv[i][0], lv[j - 1][0]; ty = {k for _, k in lv[i:j]}
                nr = int(((r1 >= lo - .25 * a) & (r1 <= hi + .25 * a)).sum())
                Z.append((q, lo, hi, len(ty) + min(nr, 3), sum(1 << k for k in ty), len(ty) >= 2 and nr >= 2))   # сильный: ≥ 2 вида, ≥ 2 разворота
                i = j
        self.Z = pd.DataFrame(Z, columns=["q", "lo", "hi", "str", "ty", "strong"])

    @staticmethod
    def piv(b, rule):
        """Развороты (3 бара с каждой стороны): время подтверждения и цена."""
        ph, pl = pivots(b.high.to_numpy(), b.low.to_numpy(), 3); t = (b.index + pd.Timedelta(rule)).to_numpy().astype("datetime64[ns]")
        i, j = np.isfinite(ph), np.isfinite(pl); T = np.r_[t[i], t[j]]; V = np.r_[ph[i], pl[j]]; o = np.argsort(T, kind="stable"); return T[o], V[o]

    def bars(self, tf):
        b = self.m1.groupby(self.m1.index.floor(f"{tf}min")).agg({"high": "max", "low": "min", "close": "last"}); d, hr = tday(b.index)
        v, u = d.to_numpy(), self.days.to_numpy()
        return dict(H=b.high.to_numpy(), L=b.low.to_numpy(), C=b.close.to_numpy(), ds=np.searchsorted(v, u), de=np.searchsorted(v, u, side="right"),
                    te=(b.index + pd.Timedelta(minutes=tf)).to_numpy().astype("datetime64[ns]"), hr=hr)

    def events(self, B, lo=None, hi=None):
        Z = self.Z; lo = Z.lo.to_numpy() if lo is None else lo; hi = Z.hi.to_numpy() if hi is None else hi
        r = scan(B["H"], B["L"], B["C"], B["ds"], B["de"], Z.q.to_numpy(), lo, hi, self.A, self.pc)
        e = pd.DataFrame(r, columns=["bar", "d", "z", "kind", "ext", "ei"]); e["te"] = B["te"][e.bar]; e["q"] = Z.q.to_numpy()[e.z]
        e["str"] = Z.str.to_numpy()[e.z]; e["ty"] = Z.ty.to_numpy()[e.z]; e["strong"] = Z.strong.to_numpy()[e.z]; e["eh"] = B["hr"][e.ei]
        e = e[e.te >= Y0].sort_values(["te", "strong", "str", "z"], ascending=[True, False, False, True], kind="stable").reset_index(drop=True)
        return e

    def window(self, te):
        X, t = self.X, self.t; kb, d1, atr, cell = X.at(te); n = len(self.Ft); f = np.minimum(np.searchsorted(t, te), len(t) - 1)
        ok = (kb >= 15) & (kb + 24 < n) & ((t[f] - te) < np.timedelta64(5, "m")) & np.isfinite(atr)
        end = self.Ft[np.minimum(kb + 24, n - 1)] + (te - self.Ft[np.maximum(kb, 0)]); last = np.searchsorted(t, end) - 1 - f
        return f, np.where(ok & (last < 3000), last, -1), d1, atr, cell

    def run(self, f, d, sd, tp, last, sp=SPR):
        return simul(*self.px, self.nt, f, np.asarray(d, np.int64), np.asarray(sd, float), np.asarray(tp, float), last, sp)


def good_hours(D):
    """Часы NY, где чаще ставится максимум или минимум дня, — только по прошлым годам."""
    H = extremes(D); cnt = {y: np.bincount(np.r_[H.hi[H.y < y], H.lo[H.y < y]], minlength=24) for y in range(2017, 2027)}
    return {y: set(np.argsort(-c, kind="stable")[:GOODH]) for y, c in cnt.items()}


def extremes(D):
    """Час максимума и минимума каждого дня — по часовым барам (2016 год есть только в них)."""
    h, l = D.h1.high.to_numpy(), D.h1.low.to_numpy(); d, hr = tday(D.h1.index); v = d.to_numpy(); u = np.unique(v); r = []
    for x, a, b in zip(u, np.searchsorted(v, u), np.searchsorted(v, u, side="right")):
        if b - a >= 18:
            r.append((pd.Timestamp(x).year, hr[a + h[a:b].argmax()], hr[a + l[a:b].argmin()]))
    return pd.DataFrame(r, columns=["y", "hi", "lo"])


def clock(D, rng):
    """Часы экстремумов против случайного пути: у пятиминутных приращений дня случайные знаки, волатильность по часам та же."""
    c, t = D.px[3], D.t; ob = np.zeros(24); nu = np.zeros((NPERM, 24)); n = 0; ends = 0; en = np.zeros(NPERM)
    for a, b in zip(D.a0, D.a1):
        if b - a < 1000 or t[a] < Y0:
            continue
        x = c[a:b:5]; hr = D.hr[a:b:5]; r = np.diff(x); w = np.cumsum(r * rng.choice([-1., 1.], (NPERM, len(r))), 1); w = np.c_[np.zeros(NPERM), w]
        i, j = hr[x.argmax()], hr[x.argmin()]; ob[i] += 1; ob[j] += 1; I, J = hr[w.argmax(1)], hr[w.argmin(1)]; k = np.arange(NPERM); nu[k, I] += 1; nu[k, J] += 1
        ends += i in (18, 16) or j in (18, 16); en += np.isin(I, (18, 16)) | np.isin(J, (18, 16)); n += 1
    m, s = nu.mean(0), nu.std(0); s = np.where(s > 0, s, 1); z = (ob - m) / s; mx = np.abs((nu - m) / s).max(1)
    print(f"## 1. Когда золото ставит максимум и минимум дня ({n} дней, час Нью-Йорка, день 18:00–17:00)")
    print(" час  факт %  случайно %   z   p (с поправкой)")
    for k in [*range(18, 24), *range(17)]:
        print(f"  {k:2d}   {50 * ob[k] / n:5.1f}   {50 * m[k] / n:5.1f}   {z[k]:+5.1f}   {(np.sum(mx >= abs(z[k])) + 1) / (NPERM + 1):.3f}")
    print(f"максимум или минимум в первый или последний час: факт {ends / n:.0%}, случайно {en.mean() / n:.0%}, p {(np.sum(en >= ends) + 1) / (NPERM + 1):.3f}")


def cond(e, good):
    y = pd.DatetimeIndex(e.te).year; tm = np.array([h in good[k] for h, k in zip(e.eh, y)], bool); s = e.strong.to_numpy(); k = e.kind.to_numpy() == 1
    return [~k, k, k & s, k & tm, k & s & tm]


def variants(D, e, good, d1):
    m = cond(e, good); w = e.d.to_numpy() == d1
    return [(c, dm, m[i] & (w if dm == "по D1" else True)) for i, c in enumerate(CONDS) for dm in ("все", "по D1")]


def stops(D, e, f, atr):
    """Выход А: стоп 3 ATR, 24 часа. Выход Б: стоп за экстремумом у уровня (не меньше 0.5 ATR), тейк 3R, не дольше 24 часов."""
    d = e.d.to_numpy(); a = np.maximum(3 * atr, P.MIN_STOP); b = np.maximum(np.maximum(d * (D.px[0][f] - e.ext.to_numpy()) + .25 * atr, .5 * atr), P.MIN_STOP)
    return (("24 ч", a, np.full(len(e), np.inf)), ("за уровнем, 3R", b, np.full(len(e), 3.)))


def book(e, f, R, X, m):
    i = np.flatnonzero(m & np.isfinite(R)); s = i[P.one_position(f[i], X[i])] if len(i) else i
    T = pd.DatetimeIndex(e.te.to_numpy()[s]); return pd.DataFrame(dict(i=s, d=e.d.to_numpy()[s], R=R[s], te=T, y=T.year, mo=T.year * 12 + T.month))


def selftest(D):
    rng = np.random.default_rng(0); n = len(D.t); f = np.sort(rng.integers(n // 5, n - 5000, 3000)); d = rng.choice([-1, 1], 3000); sd = rng.uniform(2, 20, 3000); last = rng.integers(1, 1400, 3000)
    P.SPREAD = SPR; W = P.Windows(D.t, *D.px, D.nt, f, d, 1400)
    for tp in (None, 3.):
        a, _ = W.run(sd, last, tp, None); b, _ = D.run(f, d, sd, np.full(3000, tp or np.inf), last); assert np.allclose(a, b), "сделки"
    full = {tf: D.events(D.bars(tf)) for tf in TFS}; gh = good_hours(D); c = ["te", "d", "kind", "ext", "str", "ty", "strong", "eh"]; tot = 0
    for cut in rng.integers(n // 4, n, 12):
        T = D.t[cut]; lo = max(0, cut - 90 * 1400); q = Data(D.m1.iloc[lo:cut]); warm = D.t[cut] - np.timedelta64(20, "D")
        for tf in TFS:
            a, b = full[tf], q.events(q.bars(tf)); a, b = (x[(x.te < T) & (x.te > warm)][c].sort_values(c).reset_index(drop=True) for x in (a, b)); tot += len(a)
            assert len(a) == len(b) and np.allclose(a.drop(columns="te").to_numpy(float), b.drop(columns="te").to_numpy(float)) and (a.te == b.te).all(), (T, tf, len(a), len(b))
    y = 2023; k = Data(D.m1[D.m1.index < "2022-12-30"]); assert good_hours(k)[y] == gh[y] or len(good_hours(k)[y] ^ gh[y]) <= 2, "часы"
    print(f"selftest OK: сделки совпали с прежним движком, {tot} событий совпали на обрезанных данных")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = Data(m1)
    if a.selftest:
        return selftest(D)
    good = good_hours(D); BR = {tf: D.bars(tf) for tf in TFS}; E = {tf: D.events(BR[tf]) for tf in TFS}
    if a.count:
        print(f"зон {len(D.Z)} на {D.Z.q.nunique()} дней"); print("хорошие часы:", {y: sorted(int(x) for x in v) for y, v in good.items()})
        for tf, e in E.items():
            k = e[e.kind == 1]; print(NAME[tf], "сильных", int(k.strong.sum()), "касаний", (e.kind == 0).sum(), "остановок", len(k), "по силе", k.str.value_counts().sort_index().to_dict(), "условия", [int(x.sum()) for x in cond(e, good)])
        return
    rng = np.random.default_rng(SEED); clock(D, rng); pd.set_option("display.width", 200)
    gt = np.unique(m1.index[m1.index >= Y0].floor("5min").to_numpy()).astype("datetime64[ns]"); gf, gl, _, ga, gc = D.window(gt); ok = np.flatnonzero(gl >= 0)
    pool = pd.Series(ok).groupby(gc[ok]).apply(np.asarray); res = []; keep = {}; Zr = []; ob = []
    for tf in TFS:
        e = E[tf]; f, last, d1, atr, cell = D.window(e.te.to_numpy()); V = variants(D, e, good, d1); d = e.d.to_numpy()
        ii = np.array([pool[c][rng.integers(0, len(pool[c]), NRUN)] if c in pool.index else np.zeros(NRUN, int) for c in cell]).ravel(); keep[tf] = (e, f, last, d1, atr)
        # ложные уровни: каждая зона сдвинута на 0.5–1.5 ATR прочь от настоящих
        fk = []
        zlo, zhi, zq = D.Z.lo.to_numpy(), D.Z.hi.to_numpy(), D.Z.q.to_numpy(); za = D.A[zq]
        for _ in range(NFAKE):
            sh = rng.choice([-1, 1], len(zq)) * rng.uniform(.5, 1.5, len(zq)) * za; o = zq * 1e6; j = np.searchsorted(o + zlo, o + zlo + sh); bad = np.zeros(len(zq), bool)
            for u in (j - 1, j):
                u = np.clip(u, 0, len(zq) - 1); bad |= (zq[u] == zq) & (zlo[u] - .25 * za <= zhi + sh) & (zhi[u] + .25 * za >= zlo + sh)
            sh = np.where(bad, 1e7, sh); x = D.events(BR[tf], zlo + sh, zhi + sh); w = D.window(x.te.to_numpy()); Q = variants(D, x, good, w[2]); y = []
            for _, sd, tp in stops(D, x, w[0], w[3]):
                r, xx = D.run(w[0], x.d.to_numpy(), sd, tp, w[1]); y.append([book(x, w[0], r, xx, m).R.mean() for _, _, m in Q])
            fk.append(y)
        fk = np.array(fk)                                             # ложный набор × выход × вариант
        for xi, (xn, sd, tp) in enumerate(stops(D, e, f, atr)):
            R, X = D.run(f, d, sd, tp, last); q = np.repeat(sd / atr, NRUN) * ga[ii]
            G = D.run(gf[ii], np.repeat(d, NRUN), np.maximum(q, P.MIN_STOP), np.repeat(tp, NRUN), gl[ii])[0].reshape(-1, NRUN)
            for vi, (c, dm, m) in enumerate(V):
                b = book(e, f, R, X, m); v = np.nanmean(G[b.i], 0); Zr.append((v - v.mean()) / v.std()); ob.append((b.R.mean() - v.mean()) / v.std())
                res.append((tf, c, dm, xn, b, v.mean(), (np.sum(fk[:, xi, vi] >= b.R.mean()) + 1) / (NFAKE + 1), fk[:, xi, vi].mean()))
    Zr = np.array(Zr); mx = Zr.max(0); print(f"\n## 2. Торговля от уровня: {len(res)} вариантов, спред 0.25; случ. — средний R случайных входов, ложн. — у ложных уровней"); rows = []
    for (tf, c, dm, xn, b, rv, pf, fm), o, z in zip(res, ob, Zr):
        s = PC.stat(b); p = (np.sum(mx >= o) + 1) / (NRUN + 1); ok = p <= .05 and pf <= .05 and s["e1722"] > 0 and s["e2326"] > 0 and s["yplus"] >= 7
        rows.append(dict(tf=NAME[tf], cond=c, dir=dm, exit=xn, n=s["n"], R=s["R"], e1722=s["e1722"], e2326=s["e2326"], total=s["total"], dd=s["dd"], yplus=s["yplus"], rnd=rv, fake=fm, p1=(np.sum(z >= o) + 1) / (NRUN + 1), p=p, p_fake=pf, ok=ok))
    df = pd.DataFrame(rows); os.makedirs("tester/results/pattern-data", exist_ok=True); df.to_csv("tester/results/pattern-data/three-locks.csv", index=False)
    print(df.round(3).to_string(index=False)); print("принято:", int(df.ok.sum()))

    print("\n## 3. Сила уровня: остановки, стоп 3 ATR, 24 часа, каждое событие отдельно (без отбора одной позиции), R минус случайные того же часа")
    for tf in TFS:
        e, f, last, d1, atr = keep[tf]; k = np.flatnonzero(e.kind == 1); d = e.d.to_numpy()[k]; R = D.run(f[k], d, np.maximum(3 * atr[k], 1.), np.full(len(k), np.inf), last[k])[0]
        s = e.str.to_numpy()[k]; ty = e.ty.to_numpy()[k]; w = d == d1[k]
        print(f"{NAME[tf]:4s} по силе: " + " | ".join(f"{a}: {np.nanmean(R[q]):+.3f} ({q.sum()})" for a, q in [(str(i), s == i) for i in range(1, 6)] + [("6+", s >= 6)] if q.sum() > 20))
        print("     по виду: " + " | ".join(f"{n}: {np.nanmean(R[(ty >> i) & 1 == 1]):+.3f} ({((ty >> i) & 1).sum()})" for i, n in enumerate(TYPES)) + f" | по D1 {np.nanmean(R[w]):+.3f}, против {np.nanmean(R[~w]):+.3f}")

    print("\n## 4. Вместе с Alchemist (уровни H1)")
    X, F = D.X, D.X.F; up, dn = S.h4_filter(D.h1, F); al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1 and X.d1[i - 1] == 1])
    at = D.Ft[al]; al, at = al[at >= Y0], at[at >= Y0]; f, last, _, atr, _ = D.window(at); one = np.ones(len(al), int); R, XX = D.run(f, one, np.maximum(3 * atr, 1.), np.full(len(al), np.inf), last); ea = pd.DataFrame(dict(te=at, d=one))
    bk = lambda m: book(ea, f, R, XX, m); T = np.ones(len(al), bool); A = bk(T); PC.line("Alchemist", PC.stat(A)); ir = stretch(F)[1][al - 1] < .75; PC.line("Alchemist + растянутость", PC.stat(bk(ir)))
    qd = np.searchsorted(D.a0, f, side="right") - 1; Z = D.Z[D.Z.strong]; bz = dict(list(Z.groupby("q"))); px = D.px[0][f]
    ban = np.array([q in bz and bool(((bz[q].lo > p) & (bz[q].lo <= p + a)).any()) for q, p, a in zip(qd, px, atr)])
    e = E[60]; g = e[(e.kind == 1) & (e.d == 1) & e.strong].te.to_numpy(); j = np.searchsorted(g, at, side="right") - 1
    conf = (j >= 0) & (np.searchsorted(D.Ft, at) - np.searchsorted(D.Ft, g[np.maximum(j, 0)]) <= 24); Q, o = [], []; V = [("запрет: сильный уровень над ценой ближе 1 ATR", ~ban), ("подтверждение: отбой от сильной поддержки за 24 ч", conf)]
    for _, k in V:
        r = bk(k).R.mean(); z = np.array([bk(rng.permutation(k)).R.mean() for _ in range(1000)]); Q.append((z - z.mean()) / z.std()); o.append((r - z.mean()) / z.std())
    mx = np.max(Q, 0)
    for (n, k), v in zip(V, o):
        PC.line(n, PC.stat(bk(k)), (np.sum(mx >= v) + 1) / 1001); PC.line("   отброшенные", PC.stat(bk(~k))); PC.line("   то же + растянутость", PC.stat(bk(k & ir)))
    N = next(r[4] for r in res if r[:4] == (60, "все три", "по D1", "24 ч")); two = pd.concat([A, N]).sort_values("te"); PC.line("два бота: Alchemist + три замка H1, по 0.5 %", PC.stat(two, .5))
    um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); u, v = (np.bincount(b.mo - um[0], b.R, len(um)) for b in (A, N)); sh = lambda x: x.mean(-1) / x.std(-1) * np.sqrt(12)
    i = rng.integers(0, len(um), (5000, len(um))); print(f"Шарп: Alchemist {sh(u):.2f}, вместе {sh(u + v):.2f}; доля «не лучше» {np.mean(sh((u + v)[i]) <= sh(u[i])):.3f}; связь по месяцам {np.corrcoef(u, v)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
