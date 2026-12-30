"""Идея 3: вчерашний профиль объёма (зона 70 %, цена наибольшего объёма) — docs/prereg/2026-12-30-value-area.md.

    python3 tester/tools/value_area.py --m1 ic.pkl --exness ex.pkl [--count | --selftest]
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

COST, SHARE, BIN, NRUN, NFAKE, NPERM, SEED = .17, .7, .1, 1000, 40, 5000, 20270104
BACK, THRU = .5, .25                         # «удержал»: назад на 0.5 ATR раньше, чем насквозь на 0.25 ATR
LEVELS = ("верх зоны", "низ зоны", "цена объёма")
VARS = ("выход из зоны", "откат к краю", "от края к цене объёма")      # главный — первый
G = {}


def profile(lo, hi, w, step):
    """Тики минуты поровну по всем ступеням её хода; зона — от главной ступени к соседней с большим объёмом, пока не наберётся 70 %. Возврат: низ, цена, верх."""
    a, b = np.floor(lo / step).astype(np.int64), np.floor(hi / step).astype(np.int64); m = a.min(); n = b.max() - m + 2; k = w / (b - a + 1); v = np.zeros(n); np.add.at(v, a - m, k); np.add.at(v, b - m + 1, -k); v = np.cumsum(v)[:-1]
    c = int(v.argmax()); i = j = c; s = v[c]; tot = v.sum()
    while s < SHARE * tot:
        dn, up = (v[i - 1] if i > 0 else -1.), (v[j + 1] if j + 1 < len(v) else -1.)
        if up >= dn:
            j += 1; s += up
        else:
            i -= 1; s += dn
    return (i + m) * step, (c + m + .5) * step, (j + m + 1) * step


def levels(D):
    """На каждый торговый день (18:00–17:00 NY): ATR на его начало и уровни прошлого дня, если тот полный (от 1000 минут) и был не раньше чем 4 дня назад."""
    o, h, l, c = D.px; w = D.m1.tv.to_numpy().astype(float); out = np.full((len(D.days), 3), np.nan)
    for q in range(1, len(D.days)):
        z = slice(D.a0[q - 1], D.a1[q - 1]); a = D.A[q]
        if D.a1[q - 1] - D.a0[q - 1] >= 1000 and D.days[q] - D.days[q - 1] <= pd.Timedelta("4D") and np.isfinite(a) and D.t[D.a0[q]] >= C.Y0:
            v0, p, v1 = profile(l[z], h[z], w[z], BIN * a); out[q] = v1, v0, p
    return out


def touch(D, q, L):
    """Первое касание цены L за день q: сторона подхода (+1 — сверху) и исход: 1 — отошла назад раньше, 0 — прошла насквозь, −1 — не решилось до конца дня; −2 — касания нет."""
    o, h, l, c = D.px; a, b = D.a0[q], D.a1[q]; A = D.A[q]; s = 1 if o[a] > L else -1; H, M = (h[a:b], l[a:b]) if s == 1 else (-l[a:b], -h[a:b]); x = s * L
    if s * o[a] - x < .1 * A:
        return s, -2
    k = np.flatnonzero(M <= x)
    if not len(k):
        return s, -2
    k = k[0]; dn = np.flatnonzero(M[k:] <= x - THRU * A); up = np.flatnonzero(H[k + 1:] >= x + BACK * A); i = dn[0] if len(dn) else 10 ** 9; j = up[0] + 1 if len(up) else 10 ** 9
    return s, -1 if i == j == 10 ** 9 else int(j < i)


def signals(D, V):
    """Три правила по закрытым свечам H1 внутри дня, не больше одного сигнала каждого правила в день.
    0: день открылся в зоне, первая H1 закрылась за краем — по ходу. 1: день открылся за зоной, первая H1 коснулась края и закрылась не за ним — от края.
    2: день открылся в зоне, H1 коснулась края и закрылась внутри, до выхода из зоны — к цене объёма."""
    B = D.bars(60); H, L, K, te = B["H"], B["L"], B["C"], B["te"]; o = D.px[0]; out = []
    for q in np.flatnonzero(np.isfinite(V[:, 0])):
        up, dn, p = V[q]; a, b = B["ds"][q], B["de"][q]; x = o[D.a0[q]]; f = [False] * 3
        for i in range(a, b):
            if dn <= x <= up:
                s = 1 if K[i] > up else -1 if K[i] < dn else 0
                if s:
                    out.append((te[i], s, 0, 0., q)); break
                if not f[2]:
                    s = 1 if L[i] <= dn else -1 if H[i] >= up else 0
                    if s and s * (p - K[i]) > .25 * D.A[q]:
                        out.append((te[i], s, 2, p, q)); f[2] = True
            else:
                s = 1 if x > up else -1; g = up if s == 1 else dn
                if s * (K[i] - g) < 0:
                    break
                if (L[i] <= g) if s == 1 else (H[i] >= g):
                    out.append((te[i], s, 1, 0., q)); break
    e = pd.DataFrame(out, columns=["te", "d", "k", "tp", "q"]); return e.sort_values(["te", "k"], kind="stable").reset_index(drop=True)


def _pool(a):
    s, i = a; Q, f, last, atr = G["Q"], G["f"], G["last"], G["atr"]; n = len(i); d = np.full(n, s); return C.sim(Q, f[i], d, np.maximum(3 * atr[i], P.MIN_STOP), last[i], COST, es=E.esd(1., atr[i]), ew=360)[0]


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = C.minutes(a.m1); D = T.Data(m1); V = levels(D); e = signals(D, V); te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); f, last, _, atr, cell = D.window(te)
    if a.selftest:
        C.check_sim(D, te, d, f, last, atr); rng = np.random.default_rng(3); n = 0
        for cut in rng.integers(len(m1) // 3, len(m1), 5):
            X = D.t[cut]; x = signals(*(lambda q: (q, levels(q)))(T.Data(m1.iloc[:cut]))); w = te < X - np.timedelta64(2, "h"); v = x.te.to_numpy() < X - np.timedelta64(2, "h"); assert w.sum() == v.sum() and np.allclose(e[w][["d", "k", "tp"]], x[v][["d", "k", "tp"]]) and (e.te[w].to_numpy() == x.te[v].to_numpy()).all(); n += w.sum()
        for q in rng.choice(np.flatnonzero(np.isfinite(V[:, 0])), 60, replace=False):   # профиль простым счётом
            z = slice(D.a0[q - 1], D.a1[q - 1]); st = BIN * D.A[q]; cnt = {}
            for lo, hi, t in zip(D.px[2][z], D.px[1][z], m1.tv.to_numpy()[z]):
                r = range(int(np.floor(lo / st)), int(np.floor(hi / st)) + 1)
                for k in r:
                    cnt[k] = cnt.get(k, 0) + t / len(r)
            assert np.isclose((max(cnt, key=cnt.get) + .5) * st, V[q, 2]); s = sum(v for k, v in cnt.items() if V[q, 1] - 1e-6 <= (k + .5) * st <= V[q, 0] + 1e-6) / sum(cnt.values()); assert SHARE - 1e-9 <= s < .85, s
        return print("без заглядывания вперёд:", n, "сигналов; профиль: 60 дней")
    days = np.flatnonzero(np.isfinite(V[:, 0]))
    if a.count:
        ht = np.array([[touch(D, q, V[q, k])[1] != -2 for k in range(3)] for q in days]); print("дней", len(days), "ширина зоны, ATR H1:", np.round(np.nanmedian((V[days, 0] - V[days, 1]) / D.A[days]), 2), "| касаний", dict(zip(LEVELS, ht.sum(0).tolist())))
        return print("сигналов", {VARS[k]: int(((e.k == k) & (last >= 0)).sum()) for k in range(3)})
    rng = np.random.default_rng(SEED); yr = np.array([x.year for x in D.days]); mo = (yr - 2017) * 12 + np.array([x.month for x in D.days]) - 1
    # 1. карта: удержал ли уровень чаще, чем соседние цены (сдвиг 0.5–1.5 ATR в случайную сторону, 40 раз на уровень)
    print("## 1. Первое касание: доля «удержал»"); M, N = [], []
    for k in range(3):
        r = [(q, *touch(D, q, V[q, k])) for q in days]; r = [(q, z) for q, s, z in r if z >= 0]; g = np.zeros((118, 4))
        for q, z in r:
            g[mo[q], 0] += z; g[mo[q], 1] += 1
        for q in days:
            for x in V[q, k] + rng.choice([-1, 1], NFAKE) * rng.uniform(.5, 1.5, NFAKE) * D.A[q]:
                z = touch(D, q, x)[1]
                if z >= 0:
                    g[mo[q], 2] += z; g[mo[q], 3] += 1
        s = g.sum(0); w = (yr[np.array([q for q, _ in r])] < 2023); zz = np.array([z for _, z in r]); base = s[2] / s[3]; v = g[:, 0] - g[:, 1] * base; M.append(v); print(f"{LEVELS[k]:14s} касаний {int(s[1])}, удержал {s[0] / s[1]:.1%}, соседние цены {base:.1%}, разница {s[0] / s[1] - base:+.1%} (2017–22 {zz[w].mean() - base:+.1%}, 2023–26 {zz[~w].mean() - base:+.1%})")
    M = np.array(M); sd = np.sqrt((M ** 2).sum(1)); t = M.sum(1) / sd; mx = (rng.choice([-1, 1], (NPERM, 118)) @ M.T / sd).max(1); print("t:", np.round(t, 2), "p с поправкой на 3:", [round(C.pval(mx, x), 4) for x in t])
    # 2. торговля
    Q = C.prices(m1); sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr); pr = C.pool(D); G.update(Q=Q, **pr); i = np.flatnonzero(pr["last"] >= 0); parts = np.array_split(i, 40)
    with Pool(4) as p:
        r = p.map(_pool, [(s, x) for s in (1, -1) for x in parts], chunksize=1)
    RP = {s: np.full(len(pr["last"]), np.nan) for s in (1, -1)}; RP[1][i] = np.concatenate(r[:40]); RP[-1][i] = np.concatenate(r[40:])
    tp = np.where(e.k == 2, np.abs(e.tp.to_numpy() - Q["px"][0][f]), 1e9); ex = C.prices(pd.read_pickle(a.exness)); fe, le = C.on_other(D, te, last, ex); ii = C.draw(pr, cell, NRUN, rng); res = []
    run = lambda Q_, f_, la, cost, slip=0., swap=None: C.sim(Q_, f_, d, sd, la, cost, es=es, ew=360, tp=tp, slip=slip, swap=swap)
    R, X, _ = run(Q, f, last, COST); print("\n## 2. Торговля: стоп 1 ATR первые 6 ч, потом 3 ATR, 24 ч (третье правило — ещё тейк у цены объёма)")
    for k in range(3):
        m = (e.k == k).to_numpy(); b = C.book(te, d, f, last, R, X, m); s = C.stat(b); j = b.i.to_numpy(); u = np.where(d[j][:, None] == 1, RP[1][ii[j]], RP[-1][ii[j]])
        if k == 2:                                             # случайные входы третьего правила — с тем же тейком в долях ATR
            g = ii[j]; u = np.array([C.sim(Q, pr["f"][g[:, q]], d[j], np.maximum(3 * pr["atr"][g[:, q]], P.MIN_STOP), pr["last"][g[:, q]], COST, es=E.esd(1., pr["atr"][g[:, q]]), ew=360, tp=tp[j] / atr[j] * pr["atr"][g[:, q]])[0] for q in range(300)]).T; u = np.repeat(u, 4, 1)[:, :NRUN]
        res.append((k, m, s, np.nanmean(u, 0)))
    mx = np.max([(v - v.mean()) / v.std() for *_, v in res], 0)
    for k, m, s, v in res:
        p = C.pval(mx, (s["R"] - v.mean()) / v.std()); C.line(VARS[k], s, f"\n      случайные входы {v.mean():+.3f} ± {v.std():.3f}, p с поправкой {p:.4f}"); st = []
        for nm, q in (("0.25 и проскальзывание 0.10", (Q, f, last, .25, .1)), ("Exness с 2023, 0.25", (ex, fe, le, .25)), ("своп 1.89", (Q, f, last, COST, 0., 1.89))):
            r, x, _ = run(*q); y = C.stat(C.book(te, d, q[1], q[2], r, x, m)); st.append(y["total"] > 0); print(f"      {nm}: {y['total']:+.1f}, отн. {y['rdd']:+.2f}", end=";")
        K = [p <= .0125, s["R"] > 0, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, st[0] and st[1]]; print(f"\n      условия 1–5: {''.join('+' if x else '−' for x in K)} | принято: {all(K)}")


if __name__ == "__main__":
    main()
