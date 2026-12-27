"""Пробой сильного уровня — docs/prereg/2026-12-27-strong-break.md. Уровни и их сила — из three_locks.py.

    pip install numba
    python3 tester/tools/strong_break.py --m1 ic.pkl [--count | --selftest]
"""
import argparse
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("NUMBA_NUM_THREADS", "1")            # параллельность — по таймфреймам
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402
import three_locks as T  # noqa: E402
from stretch_index import stretch  # noqa: E402

TFS, NAME, Y0 = T.TFS, T.NAME, T.Y0
CONDS = ("любой уровень", "сильный", "сильный + сорвавшийся возврат")
EXITS = ("24 ч", "за уровнем, 3R", "1 час")
NRUN, NFAKE, SEED = 300, 100, 20261230
D = None


@njit(cache=False)
def scan(H, L, C, ds, de, zday, zlo, zhi, A, pc):
    """Пробои: s=+1 — вверх, s=−1 — вниз (цены зеркалятся). Вид 0 — пробой, 1 — сорвавшийся возврат после него."""
    out = []
    for z in range(len(zday)):
        q = zday[z]; a = A[q]
        for s in (1, -1):
            lo, hi = (zlo[z], zhi[z]) if s == 1 else (-zhi[z], -zlo[z])
            st = 1 if s * pc[q] <= lo - .5 * a else 0; edge = 0.
            for i in range(ds[q], de[q]):
                hh, ll = (H[i], L[i]) if s == 1 else (-L[i], -H[i]); cc = s * C[i]
                if st == 0:
                    if ll <= lo - .5 * a:
                        st = 1
                elif st == 1:
                    if cc > hi + .25 * a:
                        out.append((i, s, z, 0)); st = 2
                elif st == 2:
                    if cc < hi:
                        st = 3; edge = hh
                elif cc > max(edge, hi):
                    out.append((i, s, z, 1)); break
    return out


def events(D, B, lo=None, hi=None):
    Z = D.Z; lo = Z.lo.to_numpy() if lo is None else lo; hi = Z.hi.to_numpy() if hi is None else hi
    e = pd.DataFrame(scan(B["H"], B["L"], B["C"], B["ds"], B["de"], Z.q.to_numpy(), lo, hi, D.A, D.pc), columns=["bar", "d", "z", "kind"])
    e["te"] = B["te"][e.bar]; e["str"] = Z.str.to_numpy()[e.z]; e["strong"] = Z.strong.to_numpy()[e.z]
    e["far"] = np.where(e.d == 1, lo[e.z], hi[e.z])                     # дальний край зоны — для стопа
    return e[e.te >= Y0].sort_values(["te", "strong", "str", "z"], ascending=[True, False, False, True], kind="stable").reset_index(drop=True)


def variants(e, d1):
    k, s, w = e.kind.to_numpy() == 0, e.strong.to_numpy(), e.d.to_numpy() == d1
    return [(c, dm, m & (w if dm == "по D1" else True)) for c, m in zip(CONDS, (k, k & s, ~k & s)) for dm in ("все", "по D1")]


def exits(D, e, f, atr, last):
    """Стоп, тейк и длина для трёх выходов."""
    d = e.d.to_numpy(); n = len(e); inf = np.full(n, np.inf); m = lambda x: np.maximum(x, P.MIN_STOP)
    b = np.maximum(d * (D.px[0][f] - e.far.to_numpy()) + .25 * atr, .5 * atr)
    return (m(3 * atr), inf, last), (m(b), np.full(n, 3.), last), (m(atr), inf, hour(D, f, last))


def hour(D, f, last):
    h = np.searchsorted(D.t, D.t[f] + np.timedelta64(60, "m")) - 1 - f
    return np.where(last < 0, -1, np.minimum(h, last))


def work(tf):
    rng = np.random.default_rng(SEED + tf); B = D.bars(tf); e = events(D, B); f, last, d1, atr, cell = D.window(e.te.to_numpy()); V = variants(e, d1); d = e.d.to_numpy()
    gt = np.unique(D.m1.index[D.m1.index >= Y0].floor("5min").to_numpy()).astype("datetime64[ns]"); gf, gl, _, ga, gc = D.window(gt); ok = np.flatnonzero(gl >= 0); gh = hour(D, gf, gl)
    pool = pd.Series(ok).groupby(gc[ok]).apply(np.asarray); need = np.zeros(len(e), bool)
    ii = np.array([pool[c][rng.integers(0, len(pool[c]), NRUN)] if c in pool.index else np.zeros(NRUN, int) for c in cell])
    zlo, zhi, zq = D.Z.lo.to_numpy(), D.Z.hi.to_numpy(), D.Z.q.to_numpy(); za = D.A[zq]; fk = []
    for _ in range(NFAKE):                                             # ложные уровни — как в three_locks.py
        sh = rng.choice([-1, 1], len(zq)) * rng.uniform(.5, 1.5, len(zq)) * za; o = zq * 1e6; j = np.searchsorted(o + zlo, o + zlo + sh); bad = np.zeros(len(zq), bool)
        for u in (j - 1, j):
            u = np.clip(u, 0, len(zq) - 1); bad |= (zq[u] == zq) & (zlo[u] - .25 * za <= zhi + sh) & (zhi[u] + .25 * za >= zlo + sh)
        k = ~bad; x = fake_events(B, k, zlo + sh, zhi + sh); w = D.window(x.te.to_numpy()); Q = variants(x, w[2])
        fk.append([[T.book(x, w[0], *D.run(w[0], x.d.to_numpy(), sd, tp, la), m).R.mean() for _, _, m in Q] for sd, tp, la in exits(D, x, w[0], w[3], w[1])])
    fk = np.array(fk); res = []
    for xi, (sd, tp, la) in enumerate(exits(D, e, f, atr, last)):
        R, X = D.run(f, d, sd, tp, la); bk = [T.book(e, f, R, X, m) for _, _, m in V]; u = np.unique(np.concatenate([b.i for b in bk])); pos = np.full(len(e), -1); pos[u] = np.arange(len(u))
        g = ii[u].ravel(); G = D.run(gf[g], np.repeat(d[u], NRUN), np.maximum(np.repeat(sd[u] / atr[u], NRUN) * ga[g], P.MIN_STOP), np.repeat(tp[u], NRUN), (gh if xi == 2 else gl)[g])[0].reshape(-1, NRUN)
        for vi, ((c, dm, _), b) in enumerate(zip(V, bk)):
            v = np.nanmean(G[pos[b.i]], 0); ic = T.book(e, f, *D.run(f, d, sd, tp, la, .17), V[vi][2]).R.mean()
            res.append(dict(tf=tf, cond=c, dir=dm, exit=EXITS[xi], book=b, rnd=v.mean(), z=(v - v.mean()) / v.std(), o=(b.R.mean() - v.mean()) / v.std(), fake=fk[:, xi, vi].mean(),
                            p_fake=(np.sum(fk[:, xi, vi] >= b.R.mean()) + 1) / (NFAKE + 1), ic=ic))
    # сила: разница среднего R сильных и остальных пробоев, каждое событие отдельно
    R = D.run(f, d, *exits(D, e, f, atr, last)[0])[0]; k = (e.kind == 0).to_numpy() & np.isfinite(R); s = e.strong.to_numpy(); mo = pd.DatetimeIndex(e.te).to_period("M").astype(str).to_numpy(); y = pd.DatetimeIndex(e.te).year.to_numpy(); st = []
    for nm, w in (("все", k), ("по D1", k & (d == d1))):
        g = pd.DataFrame(dict(mo=mo[w], a=R[w] * s[w], an=s[w] * 1., b=R[w] * ~s[w], bn=~s[w] * 1.)).groupby("mo").sum().to_numpy(); q = g[rng.integers(0, len(g), (4000, len(g)))].sum(1); q = q[:, 0] / q[:, 1] - q[:, 2] / q[:, 3]
        h = lambda m: R[w & m & s].mean() - R[w & m & ~s].mean(); st.append((nm, R[w & s].mean(), R[w & ~s].mean(), h(y > 0), *np.quantile(q, [.025, .975]), h(y < 2023), h(y >= 2023)))
    return res, st


def fake_events(B, k, lo, hi):
    """События у сдвинутых зон; зоны с наложением на настоящие убраны."""
    lo = np.where(k, lo, 1e7); hi = np.where(k, hi, 1e7)
    return events(D, B, lo, hi)


def selftest(m1):
    full = {tf: events(D, D.bars(tf)) for tf in TFS}; rng = np.random.default_rng(1); n = len(D.t); c = ["te", "d", "kind", "far", "str", "strong"]; tot = 0
    for cut in rng.integers(n // 4, n, 12):
        X = D.t[cut]; q = T.Data(m1.iloc[max(0, cut - 90 * 1400):cut]); warm = X - np.timedelta64(20, "D")
        for tf in TFS:
            a, b = (x[(x.te < X) & (x.te > warm)][c].sort_values(c).reset_index(drop=True) for x in (full[tf], events(q, q.bars(tf)))); tot += len(a)
            assert len(a) == len(b) and (a.te == b.te).all() and np.allclose(a.drop(columns="te").to_numpy(float), b.drop(columns="te").to_numpy(float)), (X, tf)
    e = full[60]; f, last, _, _, _ = D.window(e.te.to_numpy()); h = hour(D, f, last); g = h >= 0; assert (D.t[(f + h)[g]] < D.t[f[g]] + np.timedelta64(60, "m")).all()
    print(f"selftest OK: {tot} событий совпали на обрезанных данных")


def main():
    global D
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = T.Data(m1)
    if a.selftest:
        return selftest(m1)
    if a.count:
        for tf in TFS:
            e = events(D, D.bars(tf)); print(NAME[tf], {f"{c}, {m}": int(x.sum()) for c, m, x in variants(e, D.window(e.te.to_numpy())[2])})
        return
    with Pool(4) as p:
        out = p.map(work, (5, 15, 30, 60), chunksize=1)
    out = dict(zip((5, 15, 30, 60), out)); res = [r for tf in TFS for r in out[tf][0]]; mx = np.max([r["z"] for r in res], 0); rows = []
    for r in res:
        s = PC.stat(r["book"]); p = (np.sum(mx >= r["o"]) + 1) / (NRUN + 1); ok = p <= .05 and r["p_fake"] <= .05 and s["e1722"] > 0 and s["e2326"] > 0 and s["yplus"] >= 7
        rows.append(dict(tf=NAME[r["tf"]], cond=r["cond"], dir=r["dir"], exit=r["exit"], n=s["n"], R=s["R"], e1722=s["e1722"], e2326=s["e2326"], total=s["total"], dd=s["dd"], yplus=s["yplus"], rnd=r["rnd"], fake=r["fake"],
                         p1=(np.sum(r["z"] >= r["o"]) + 1) / (NRUN + 1), p=p, p_fake=r["p_fake"], R_ic=r["ic"], ok=ok))
    df = pd.DataFrame(rows); df.to_csv("tester/results/pattern-data/strong-break.csv", index=False); pd.set_option("display.width", 220)
    print(f"## 1. Пробой: {len(df)} вариантов, спред 0.25; rnd — случайные входы, fake — ложные уровни, R_ic — издержки IC Markets (0.17)"); print(df.round(3).to_string(index=False)); print("принято:", int(df.ok.sum()))
    print("\n## 2. Сильные пробои против остальных (стоп 3 ATR, 24 часа, каждое событие отдельно)")
    for tf in TFS:
        for n, x, y, h, lo, hi, o, w in out[tf][1]:
            print(f"{NAME[tf]:4s}{n:6s} сильные {x:+.3f}, остальные {y:+.3f}, разница {h:+.3f} (95 % {lo:+.3f} … {hi:+.3f}); 2017–22 {o:+.3f}, 2023–26 {w:+.3f}")

    print("\n## 3. Вместе с Alchemist (уровни H1)"); rng = np.random.default_rng(SEED)
    X, F = D.X, D.X.F; up, dn = S.h4_filter(D.h1, F); al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1 and X.d1[i - 1] == 1]); al = al[D.Ft[al] >= Y0]
    at = D.Ft[al]; f, last, _, atr, _ = D.window(at); one = np.ones(len(al), int); R, XX = D.run(f, one, np.maximum(3 * atr, 1.), np.full(len(al), np.inf), last); ea = pd.DataFrame(dict(te=at, d=one)); bk = lambda m: T.book(ea, f, R, XX, m)
    A = bk(np.ones(len(al), bool)); PC.line("Alchemist", PC.stat(A)); ir = stretch(F)[1][al - 1] < .75; PC.line("Alchemist + растянутость", PC.stat(bk(ir))); e = events(D, D.bars(60)); e = e[(e.kind == 0) & e.strong]

    def rec(s):
        g = e[e.d == s].te.to_numpy(); j = np.searchsorted(g, at, side="right") - 1
        return (j >= 0) & (np.searchsorted(D.Ft, at) - np.searchsorted(D.Ft, g[np.maximum(j, 0)]) <= 24)
    V = [("подтверждение: за 24 ч пробит сильный уровень вверх", rec(1)), ("запрет: за 24 ч пробит сильный уровень вниз", ~rec(-1))]; Q, o = [], []
    for _, k in V:
        r = bk(k).R.mean(); z = np.array([bk(rng.permutation(k)).R.mean() for _ in range(1000)]); Q.append((z - z.mean()) / z.std()); o.append((r - z.mean()) / z.std())
    mx = np.max(Q, 0)
    for (n, k), v in zip(V, o):
        PC.line(n, PC.stat(bk(k)), (np.sum(mx >= v) + 1) / 1001); PC.line("   отброшенные", PC.stat(bk(~k))); PC.line("   то же + растянутость", PC.stat(bk(k & ir)))
    N = next(r["book"] for r in res if (r["tf"], r["cond"], r["dir"], r["exit"]) == (60, "сильный", "по D1", "24 ч")); PC.line("пробой сильного H1 по D1, 24 ч", PC.stat(N)); two = pd.concat([A, N]).sort_values("te"); PC.line("два бота по 0.5 %", PC.stat(two, .5))
    um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); u, v = (np.bincount(b.mo - um[0], b.R, len(um)) for b in (A, N)); sh = lambda x: x.mean(-1) / x.std(-1) * np.sqrt(12); i = rng.integers(0, len(um), (5000, len(um)))
    print(f"Шарп: Alchemist {sh(u):.2f}, вместе {sh(u + v):.2f}; доля «не лучше» {np.mean(sh((u + v)[i]) <= sh(u[i])):.3f}; связь по месяцам {np.corrcoef(u, v)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
