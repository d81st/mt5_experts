"""Ранний выход для тихого места и пробоя уровня H1 — docs/prereg/2026-12-29-early-exit.md.

    python3 tester/tools/early_exit.py --m1 ictv.pkl --exness combo.pkl [--count | --selftest]
"""
import argparse
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import three_locks as T  # noqa: E402
import trapped as TR  # noqa: E402
import turn_entry as TE  # noqa: E402

FINDS = TE.FINDS
ALL = 10 ** 6
VARS = ((.5, 360), (.75, 360), (1., 360), (.5, ALL), (.75, ALL), (1., ALL))     # ранний стоп в ATR H1 и сколько минут он действует; главный — первый
NRUN, SEED, COST, SLIP = 300, 20261231, .17, .10
TOUCH = 1e-9                              # касание стопа ровно в цену — уже стоп (без этого решает округление)
D = None


@njit(cache=False)
def early(o, h, l, c, nt, f, d, sd, es, ew, last, sp, slip):
    """Вход сразу; первые ew минут стоп es, потом sd (прежний, 3 ATR). Результат в прежних единицах (1 = 3 ATR); K — минута раннего выхода."""
    n = len(f); R = np.full(n, np.nan); X = np.full(n, -1); K = np.full(n, -1)
    for i in range(n):
        if last[i] < 0 or not sd[i] > 0:
            continue
        b = f[i]; e = o[b] + (sp if d[i] == 1 else 0.); k = 0
        while True:
            j = b + k; w = k < ew; g = min(es[i], sd[i]) if w else sd[i]
            if d[i] == 1:
                op, dn, cl = o[j] - e, l[j] - e, c[j] - e
            else:
                op, dn, cl = e - o[j] - sp, e - h[j] - sp, e - c[j] - sp
            if k > 0 and op <= -g + TOUCH:
                r = op - slip
            elif dn <= -g + TOUCH:
                r = -g - slip
            elif k == last[i]:
                r = cl; w = False
            else:
                k += 1; continue
            break
        R[i] = (r - ((nt[j] - nt[b]) * P.SWAP if d[i] == 1 else 0.)) / sd[i]; X[i] = j; K[i] = k if w else -1
    return R, X, K


@njit(cache=False)
def cut(o, h, l, c, nt, f, d, sd, k0, last, sp):
    """Закрытие по рынку на открытии минуты k0 (−1 — не закрывать), стоп 3 ATR."""
    n = len(f); R = np.full(n, np.nan); X = np.full(n, -1)
    for i in range(n):
        if last[i] < 0 or not sd[i] > 0:
            continue
        b = f[i]; e = o[b] + (sp if d[i] == 1 else 0.); k = 0; s = sd[i]
        while True:
            j = b + k
            if d[i] == 1:
                op, dn, cl = o[j] - e, l[j] - e, c[j] - e
            else:
                op, dn, cl = e - o[j] - sp, e - h[j] - sp, e - c[j] - sp
            if (k > 0 and op <= -s + TOUCH) or k == k0[i]:
                r = op; break
            if dn <= -s + TOUCH:
                r = -s; break
            if k == last[i]:
                r = cl; break
            k += 1
        R[i] = (r - ((nt[j] - nt[b]) * P.SWAP if d[i] == 1 else 0.)) / s; X[i] = j
    return R, X


def mon(te, R, i):
    t = pd.DatetimeIndex(te[i]); return np.bincount(t.year * 12 + t.month - 2017 * 12 - 1, np.nan_to_num(R[i]), 118)


def esd(x, atr):
    return np.maximum(x * atr, P.MIN_STOP)


def play(px, nt, f, d, sd, es, ew, last, te, sp=COST, slip=0.):
    R, X, K = early(*px, nt, f, d, sd, es, ew, last, sp, slip); return R, K, TE.book(te, d, R, TE.pick(f, R, X, last))


def noisy(px, rng):
    o, h, l, c = (x + rng.normal(0, .03, len(x)) for x in px); return o, np.maximum.reduce([o, h, l, c]), np.minimum.reduce([o, h, l, c]), c


def ratio(b):
    return PC.stat(b)["rdd"]


def work(a):
    name, v = a; q = FINDS.index(name); te, d, f, last, atr, cell, sd = TE.base(name); px, nt = D.px, D.nt; fe, le = TE.on_exness(te, last); big = np.full(len(te), 1e9); x, ew = VARS[v] if v >= 0 else (0, 0); es = esd(x, atr) if v >= 0 else big
    R, K, b = play(px, nt, f, d, sd, es, ew, last, te); out = dict(b=b, s=play(px, nt, f, d, sd, es, ew, last, te, .25, SLIP)[2], ex=play(EX[1], EX[2], fe, d, sd, es, ew, le, te, .25)[2]); nr = np.random.default_rng(SEED + q); out["nz"] = [(z.R.sum(), ratio(z)) for z in (play(noisy(px, nr), nt, f, d, sd, es, ew, last, te)[2] for _ in range(10))]
    if v < 0:
        return out
    R0, _, _ = play(px, nt, f, d, sd, big, 0, last, te); w = (K >= 0) & np.isfinite(R0); out.update(cut=w.sum() / np.isfinite(R0).sum(), rest=(R0 - R)[w].mean(), good=(R0[~w & np.isfinite(R0)]).mean(), own=(b.R.to_numpy() * (sd / es)[b.i]).mean())
    rng = np.random.default_rng(SEED + 10 * q + v); gt, gf, gl, ga, gc, pool = TR.pool_of(D); s = b.i.to_numpy(); ii = TR.draw(pool, cell[s], rng); ok = np.flatnonzero(last >= 0); rn, rc = [], []
    for g in range(NRUN):
        j = ii[:, g]; m = early(*px, nt, gf[j], d[s], np.maximum(3 * ga[j], P.MIN_STOP), esd(x, ga[j]), ew, gl[j], COST, 0.)[0]; rn.append(np.nanmean(m))
        k = np.full(len(te), -1); k[ok] = rng.permutation(K[ok]); r, xx = cut(*px, nt, f, d, sd, k, last, COST); rc.append(TR.sharpe(mon(te, r, TE.pick(f, r, xx, last))))     # закрываем столько же и тогда же, но наугад
    out.update(rn=np.array(rn), rc=np.array(rc)); return out


def touch(px, f, d, sd, X, x, last):
    """Минуты выхода могут отличаться, только если цена коснулась стопа ровно (разница меньше 1e-9): дело в округлении, результат тот же."""
    b = np.flatnonzero((X != x) & (last >= 0)); e = px[0][f[b]] + np.where(d[b] == 1, COST, 0.); j = np.minimum(X[b], x[b]); g = np.where(d[b] == 1, px[2][j] - e, e - px[1][j] - COST) + sd[b]; print("касаний ровно в цену:", len(b)); return bool((np.abs(g) < 1e-9).all())


def selftest():
    rng = np.random.default_rng(2); tot = 0; o, h, l, c = D.px
    for name in FINDS:
        te, d, f, last, atr, _, sd = TE.base(name); big = np.full(len(te), 1e9); R, X = TE.now(D.px, D.nt, f, d, sd, last, COST); r, x, _ = early(*D.px, D.nt, f, d, sd, big, 0, last, COST, 0.); assert np.allclose(R, r, equal_nan=True) and touch(D.px, f, d, sd, X, x, last); r, x = cut(*D.px, D.nt, f, d, sd, np.full(len(te), -1), last, COST); assert np.allclose(R, r, equal_nan=True)
        for x, ew in VARS:
            es = esd(x, atr); R, X, K = early(*D.px, D.nt, f, d, sd, es, ew, last, COST, SLIP)
            for i in rng.choice(np.flatnonzero(last > 400), 150, replace=False):
                z = slice(f[i], f[i] + last[i] + 1); s = d[i]; n = last[i] + 1; e = o[f[i]] + (COST if s == 1 else 0); q = 0 if s == 1 else COST; lo = (l[z] - e) if s == 1 else (e - h[z] - q); op = s * (o[z] - e) - q; cl = s * (c[z] - e) - q; g = np.where(np.arange(n) < ew, min(es[i], sd[i]), sd[i]); hit = np.flatnonzero(lo <= -g + TOUCH); j = hit[0] if len(hit) else n - 1
                v = (min(op[j], -g[j]) if j else -g[j]) - SLIP if len(hit) else cl[-1]; v -= (D.nt[f[i] + j] - D.nt[f[i]]) * P.SWAP if s == 1 else 0; assert np.isclose(v / sd[i], R[i]) and X[i] == f[i] + j and (K[i] == j if len(hit) and j < ew else K[i] == -1), (name, x, ew, i); tot += 1
    print(f"selftest OK: без раннего выхода совпало с прежним движком, {tot} сделок — с простой записью правила")


def main():
    global D, EX
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--exness", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = TE.D = T.Data(m1); e = pd.read_pickle(a.exness)[1]; e = e[(e.index >= "2023-01-01") & (e.index < P.CUT)]; EX = TE.EX = (e, tuple(e[x].to_numpy().astype(float) for x in ("open", "high", "low", "close")), P.nights_of(e.index), e.index.to_numpy().astype("datetime64[ns]"))
    if a.selftest:
        return selftest()
    if a.count:
        for n in FINDS:
            te, d, f, last, atr, _, sd = TE.base(n); print(n, "сигналов", int((last >= 0).sum()), "ранних выходов", {v: int((early(*D.px, D.nt, f, d, sd, esd(v[0], atr), v[1], last, COST, 0.)[2] >= 0).sum()) for v in VARS}, "стоп упёрся в 1 USD:", {x: f"{np.mean(x * atr[last >= 0] < 1):.0%}" for x in (.5, .75, 1.)})
        return
    jobs = [(n, v) for v in range(5, -2, -1) for n in FINDS[::-1]]
    with Pool(4) as p:
        out = dict(zip(jobs, p.map(work, jobs, chunksize=1)))
    keys = [(n, v) for n in FINDS for v in range(6)]; z = lambda y: (y - y.mean()) / y.std(); m1_ = np.max([z(out[k]["rn"]) for k in keys], 0); m2_ = np.max([z(out[k]["rc"]) for k in keys], 0); sh = lambda b: TR.sharpe(np.bincount(b.mo - 2017 * 12 - 1, b.R, 118)); rows = []
    for n in FINDS:
        o0 = out[n, -1]; s0 = PC.stat(o0["b"]); q0 = sh(o0["b"]); print(f"\n## {n}, издержки 0.17; результат в прежних единицах (1 = 3 ATR)"); PC.line("стоп 3 ATR, как сейчас", s0); print(f"      Шарп {q0:.2f}; при 0.25 и проскальзывании 0.10: {o0['s'].R.sum():+.1f}, отн. {ratio(o0['s']):+.2f}; Exness с 2023: {o0['ex'].R.sum():+.1f}, отн. {ratio(o0['ex']):+.2f}")
        for v, (x, ew) in enumerate(VARS):
            r = out[n, v]; s = PC.stat(r["b"]); q = sh(r["b"]); p1 = (np.sum(m1_ >= (s["R"] - r["rn"].mean()) / r["rn"].std()) + 1) / (NRUN + 1); p2 = (np.sum(m2_ >= (q - r["rc"].mean()) / r["rc"].std()) + 1) / (NRUN + 1); nz = sum(t > 0 and u > u0 for (t, u), (_, u0) in zip(r["nz"], o0["nz"]))
            C = [s["rdd"] > s0["rdd"] and q > q0, s["e1722"] > 0 and s["e2326"] > 0, s["yplus"] >= 7, p1 <= .05, p2 <= .05, r["s"].R.sum() > 0 and ratio(r["s"]) > ratio(o0["s"]), r["ex"].R.sum() > 0 and ratio(r["ex"]) > ratio(o0["ex"]), nz >= 8]
            PC.line(f"выход {x} ATR, {'первые 6 ч' if ew < ALL else 'всё время'}", s, p1); print(f"      Шарп {q:.2f}, у случайного закрытия {r['rc'].mean():.2f} (p={p2:.3f}); случайные входы {r['rn'].mean():+.4f}; на единицу своего риска {r['own']:+.3f}; при 0.25 и проскальзывании 0.10: {r['s'].R.sum():+.1f}, отн. {ratio(r['s']):+.2f}; Exness с 2023: {r['ex'].R.sum():+.1f}, отн. {ratio(r['ex']):+.2f}; шум 3 цента: {nz} из 10")
            print(f"      все сигналы: закрыто рано {r['cut']:.0%}, без закрытия они дали бы ещё {r['rest']:+.3f}; остальные {r['good']:+.3f} | условия 1–8: {''.join('+' if c else '−' for c in C)} | принято: {all(C)}"); rows.append(dict(find=n, stop=x, minutes=ew, **{k: s[k] for k in ("n", "R", "e1722", "e2326", "total", "dd", "rdd", "yplus")}, sharpe=q, p_random=p1, p_cut=p2, ok=all(C)))
    pd.DataFrame(rows).to_csv("tester/results/pattern-data/early-exit.csv", index=False)
    print("\n## Справка: две находки вместе, по 0.25 % на 3 ATR")
    for t, v in (("стоп 3 ATR", -1), ("главный вариант", 0)):
        b = pd.concat([out[n, v]["b"] for n in FINDS]).sort_values("te", kind="stable"); PC.line(t, PC.stat(b, .25)); print(f"      Шарп {sh(b):.2f}")


if __name__ == "__main__":
    main()
