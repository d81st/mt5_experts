"""Вход после разворота для тихого места и пробоя уровня H1 — docs/prereg/2026-12-29-reversal-entry-and-scalper.md.

    python3 tester/tools/turn_entry.py --m1 ictv.pkl --exness combo.pkl [--count | --selftest]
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

FINDS = TR.BRICKS[:2]
VARS = ((0., .25), (.25, .25), (.5, .25), (.5, .5))      # откат от цены сигнала и отскок от края, в ATR H1; главный — третий
WAIT, NRUN, SEED, COST = 360, 300, 20261230, .17
D = EX = None


@njit(cache=False)
def turn(o, h, l, f, d, pb, rb, last, wait):
    """Стоп-ордер идёт за ценой по закрытым минутам: край с момента сигнала ± отскок; до нужного отката ордера нет. Возврат: минута и цена bid."""
    n = len(f); K = np.full(n, -1); E = np.full(n, np.nan)
    for i in range(n):
        if last[i] < 0:
            continue
        s = d[i]; p0 = s * o[f[i]]; ext = p0; arm = pb[i] <= 0
        for k in range(min(wait, last[i] - 1) + 1):
            j = f[i] + k; hi = h[j] if s == 1 else -l[j]; lo = l[j] if s == 1 else -h[j]; op = s * o[j]; lev = ext + rb[i]
            if arm and hi >= lev:
                K[i] = k; E[i] = s * max(op, lev); break
            ext = min(ext, lo); arm = arm or p0 - ext >= pb[i]
    return K, E


@njit(cache=False)
def follow(o, h, l, c, nt, b0, ebid, d, sd, end, sp):
    """Сделка от заданной цены входа до стопа или до бара end."""
    n = len(b0); R = np.full(n, np.nan); X = np.full(n, -1)
    for i in range(n):
        if b0[i] < 0 or not sd[i] > 0:
            continue
        s = sd[i]; e = ebid[i] + (sp if d[i] == 1 else 0.); j = b0[i]
        while True:
            if d[i] == 1:
                op, dn, cl = (o[j] - e) / s, (l[j] - e) / s, (c[j] - e) / s
            else:
                op, dn, cl = -(o[j] + sp - e) / s, -(h[j] + sp - e) / s, -(c[j] + sp - e) / s
            if j > b0[i] and op <= -1:
                r = op; break
            if dn <= -1:
                r = -1.; break
            if j >= end[i]:
                r = cl; break
            j += 1
        R[i] = r - ((nt[j] - nt[b0[i]]) * P.SWAP / s if d[i] == 1 else 0.); X[i] = j
    return R, X


def trade(px, nt, f, d, sd, atr, last, pb, rb, sp):
    K, E = turn(*px[:3], f, d, pb * atr, rb * atr, last, WAIT); b0 = np.where(K >= 0, f + K, -1); R, X = follow(*px, nt, b0, E, d, sd, f + last, sp)
    return K, R, np.where(K >= 0, X, np.where(last >= 0, f + np.minimum(WAIT, last), -1))


def pick(f, R, X, last):
    """Одна позиция; ждущий ордер тоже занимает место. Возврат: выбранные сигналы (и без сделки)."""
    i = np.flatnonzero(last >= 0); return i[P.one_position(f[i], X[i])]


def book(te, d, R, i):
    i = i[np.isfinite(R[i])]; t = pd.DatetimeIndex(te[i]); return pd.DataFrame(dict(i=i, d=d[i], R=R[i], te=t, y=t.year, mo=t.year * 12 + t.month))


def base(name):
    e = TR.brick_events(D)[name][0]; te = e.te.to_numpy(); d = e.d.to_numpy().astype(np.int64); f, last, _, atr, cell = D.window(te); return te, d, f, last, atr, cell, np.maximum(3 * atr, P.MIN_STOP)


def now(px, nt, f, d, sd, last, sp):
    R, X = follow(*px, nt, np.where(last >= 0, f, -1), px[0][f], d, sd, f + last, sp); return R, X


def on_exness(te, last):
    """Те же сигналы, исполнение по минуткам Exness (с 2023 года)."""
    m, px, nt, t = EX; f = np.minimum(np.searchsorted(t, te), len(t) - 1); ok = (last >= 0) & (te >= np.datetime64("2023-01-01")) & (t[f] - te < np.timedelta64(5, "m"))
    end = te + np.timedelta64(1, "D"); la = np.searchsorted(t, D.t[np.minimum(np.searchsorted(D.t, te) + np.maximum(last, 0), len(D.t) - 1)], side="right") - 1 - f; return f, np.where(ok & (la > 0), la, -1)


def work(name):
    rng = np.random.default_rng(SEED + FINDS.index(name)); te, d, f, last, atr, cell, sd = base(name); px, nt = D.px, D.nt; out = {}; n = len(te)
    R0, X0 = now(px, nt, f, d, sd, last, COST); i0 = pick(f, R0, X0, last); q0 = now(px, nt, f, d, sd, last, .25); fe, le = on_exness(te, last); r0 = now(EX[1], EX[2], fe, d, sd, le, .25); ex0 = book(te, d, r0[0], pick(fe, *r0, le)).R.sum()
    out["now"] = dict(b=book(te, d, R0, i0), b25=book(te, d, q0[0], pick(f, *q0, last)), ex=ex0); gt, gf, gl, ga, gc, pool = TR.pool_of(D); ii = TR.draw(pool, cell, rng)
    noise = [tuple(x + rng.normal(0, .03, len(x)) for x in px) for _ in range(10)]; noise = [(o, np.maximum.reduce([o, h, l, c]), np.minimum.reduce([o, h, l, c]), c) for o, h, l, c in noise]; n0 = []
    for z in noise:
        r = now(z, nt, f, d, sd, last, COST); n0.append(book(te, d, r[0], pick(f, *r, last)).R.sum())
    for v, (pb, rb) in enumerate(VARS):
        K, R, X = trade(px, nt, f, d, sd, atr, last, pb, rb, COST); s = pick(f, R, X, last); b = book(te, d, R, s); q = trade(px, nt, f, d, sd, atr, last, pb, rb, .25); e = trade(EX[1], EX[2], fe, d, sd, atr, le, pb, rb, .25)
        nz = []
        for z, a in zip(noise, n0):
            r = trade(z, nt, f, d, sd, atr, last, pb, rb, COST); nz.append(book(te, d, r[1], pick(f, *r[1:], last)).R.sum() - a)
        dl, rn = [], []; ok = np.flatnonzero(last >= 0)
        for g in range(NRUN):                                      # то же ожидание, но без условия на цену: задержки перемешаны между сигналами
            k = np.full(n, -1); k[ok] = rng.permutation(K[ok]); k = np.where((k >= 0) & (k < last), k, -1); r, x = follow(*px, nt, np.where(k >= 0, f + k, -1), px[0][np.minimum(f + np.maximum(k, 0), len(D.t) - 1)], d, sd, f + last, COST)
            x = np.where(k >= 0, x, np.where(last >= 0, f + np.minimum(WAIT, last), -1)); dl.append(np.nansum(r[pick(f, r, x, last)]))
            j = ii[s, g]; r = trade(px, nt, gf[j], d[s], np.maximum(3 * ga[j], P.MIN_STOP), ga[j], gl[j], pb, rb, COST)[1]; rn.append(np.nanmean(r))
        w = np.isfinite(R0) & (K < 0); out[v] = dict(b=b, b25=book(te, d, q[1], pick(f, *q[1:], last)), ex=book(te, d, e[1], pick(fe, *e[1:], le)).R.sum(), nz=np.array(nz), dl=np.array(dl), rn=np.array(rn), miss=w.sum() / np.isfinite(R0).sum(), Rm=R0[w].mean(), Rt0=R0[np.isfinite(R0) & (K >= 0)].mean(), Rt=np.nanmean(R), wait=np.median(K[K >= 0]))
    return out


def selftest():
    rng = np.random.default_rng(1); tot = 0; o, h, l, c = D.px
    for name in FINDS:
        te, d, f, last, atr, _, sd = base(name); R, X = D.run(f, d, sd, np.full(len(f), np.inf), last, COST); r, x = now(D.px, D.nt, f, d, sd, last, COST); assert np.allclose(R, r, equal_nan=True) and (X == x)[last >= 0].all(), "вход сразу"
        for pb, rb in VARS:
            K, R, X = trade(D.px, D.nt, f, d, sd, atr, last, pb, rb, COST)
            for i in rng.choice(np.flatnonzero(last > 400), 150, replace=False):
                s = d[i]; w = slice(f[i], f[i] + WAIT + 1); H, L, O = (h[w], l[w], o[w]) if s == 1 else (-l[w], -h[w], -o[w]); ext = np.minimum.accumulate(np.r_[O[0], L])[:-1]; hit = np.flatnonzero((O[0] - ext >= pb * atr[i] - 1e-12) & (H >= ext + rb * atr[i])); tot += 1
                assert (K[i] < 0) == (len(hit) == 0)
                if len(hit):
                    k = hit[0]; assert k == K[i]; e = s * max(O[k], ext[k] + rb * atr[i]) + (COST if s == 1 else 0); z = slice(f[i] + k, f[i] + last[i] + 1); a = (l[z] - e if s == 1 else e - h[z] - COST) / sd[i]; st = np.flatnonzero(a <= -1)
                    j = st[0] if len(st) else len(a) - 1; g = ((o[z][j] - e) if s == 1 else (e - o[z][j] - COST)) / sd[i]; rr = (min(g, -1.) if j else -1.) if len(st) else ((c[z][-1] - e) if s == 1 else (e - c[z][-1] - COST)) / sd[i]
                    rr -= (D.nt[z.start + j] - D.nt[z.start]) * P.SWAP / sd[i] if s == 1 else 0; assert np.isclose(rr, R[i]), (rr, R[i])
    print(f"selftest OK: вход сразу совпал с прежним движком, {tot} входов после разворота — с простой записью правила")


def main():
    global D, EX
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--exness", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = T.Data(m1); e = pd.read_pickle(a.exness)[1]; e = e[(e.index >= "2023-01-01") & (e.index < P.CUT)]; EX = (e, tuple(e[x].to_numpy().astype(float) for x in ("open", "high", "low", "close")), P.nights_of(e.index), e.index.to_numpy().astype("datetime64[ns]"))
    if a.selftest:
        return selftest()
    if a.count:
        for nm in FINDS:
            te, d, f, last, atr, *_ = base(nm); print(nm, len(te), {v: int((turn(*D.px[:3], f, d, v[0] * atr, v[1] * atr, last, WAIT)[0] >= 0).sum()) for v in VARS})
        return
    with Pool(2) as p:
        out = dict(zip(FINDS, p.map(work, FINDS, chunksize=1)))
    Z = [(out[n][v]["dl"] - out[n][v]["dl"].mean()) / out[n][v]["dl"].std() for n in FINDS for v in range(4)]; mx = np.max(Z, 0); rows = []
    for n in FINDS:
        b0 = out[n]["now"]; s0 = PC.stat(b0["b"]); print(f"\n## {n}, издержки 0.17"); PC.line("вход сразу", s0); print(f"      при 0.25: {b0['b25'].R.sum():+.1f}R; Exness с 2023: {b0['ex']:+.1f}R")
        for v, (pb, rb) in enumerate(VARS):
            x = out[n][v]; s = PC.stat(x["b"]); o = (s["total"] - x["dl"].mean()) / x["dl"].std(); p = (np.sum(mx >= o) + 1) / (NRUN + 1); pr = (np.sum(x["rn"] >= x["Rt"]) + 1) / (NRUN + 1); PC.line(f"откат {pb}, отскок {rb} ATR", s, p)
            ok = s["total"] > s0["total"] and s["rdd"] > s0["rdd"] and s["e1722"] > s0["e1722"] and s["e2326"] > s0["e2326"] and p <= .05 and x["b25"].R.sum() > b0["b25"].R.sum() and x["ex"] > b0["ex"]
            print(f"      случайная задержка: итог {x['dl'].mean():+.1f}R; при 0.25: {x['b25'].R.sum():+.1f}R; Exness с 2023: {x['ex']:+.1f}R; шум 3 цента, разница с «сразу»: {x['nz'].min():+.1f}…{x['nz'].max():+.1f}R; ждём {x['wait']:.0f} мин\n      все сигналы: без входа {x['miss']:.0%}, при входе сразу они дали бы {x['Rm']:+.3f}R; остальные: сразу {x['Rt0']:+.3f}R, после разворота {x['Rt']:+.3f}R; против случайных моментов p={pr:.3f}; принято: {ok}")
            rows.append(dict(find=n, pull=pb, bounce=rb, **{k: s[k] for k in ("n", "R", "e1722", "e2326", "total", "dd", "yplus")}, now=s0["total"], p=p, ok=ok))
    pd.DataFrame(rows).to_csv("tester/results/pattern-data/turn-entry.csv", index=False)


if __name__ == "__main__":
    main()
