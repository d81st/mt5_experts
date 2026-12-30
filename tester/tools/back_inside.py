"""Идея 2: выход, если H1 закрылась обратно в тихом месте — docs/prereg/2026-12-30-back-inside.md.

    python3 tester/tools/back_inside.py --m1 ic.pkl --exness ex.pkl [--count | --selftest]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import early_exit as E  # noqa: E402
import hidden_liq as HL  # noqa: E402
import idea_common as C  # noqa: E402
import param_sweep as P  # noqa: E402
import three_locks as T  # noqa: E402

COST, HOURS, NRUN, SEED = .17, 6, 1000, 20270103
VARS = (("закрытие внутрь вместо стопа 1 ATR", False), ("закрытие внутрь и стоп 1 ATR", True))      # главный — первый


def signals(D):
    """Сигналы C7 и время закрытия первой H1 (из 6 после входа), которая закрылась не дальше пробитой границы."""
    e, s, _ = HL.events(D, 60); e = e[e.kind == 1].reset_index(drop=True); K, te_ = s["b"].close.to_numpy(), s["te"]; te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); i0, j = e.i0.to_numpy(), e.bar.to_numpy()
    edge = np.where(d == 1, s["bh"][i0], s["bl"][i0]); out = np.full(len(e), np.datetime64("NaT", "ns")); f, last, _, atr, _ = D.window(te)
    for k in range(HOURS, 0, -1):
        q = np.minimum(j + k, len(K) - 1); w = (j + k < len(K)) & (te_[q] <= te + np.timedelta64(HOURS, "h")) & (d * (K[q] - edge) <= 0); out[w] = te_[q][w]
    return te, d, f, last, atr, out


def minute(t, f, last, out):
    k = np.full(len(f), -1); w = ~np.isnat(out) & (last >= 0); k[w] = np.searchsorted(t, out[w]) - f[w]; return np.where(k <= last, k, -1)


def close_at(Q, f, d, sd, base, k, cost=COST):
    """То же, что sim с kx=k, но быстро: сделка base (R, минута выхода) закрывается на открытии минуты k, если дожила до неё."""
    R, X = base; w = (k >= 0) & (X >= 0) & (f + k <= X); x = f + np.maximum(k, 0); o = Q["px"][0]; x = np.minimum(x, len(o) - 1); e = o[f] + np.where(d == 1, cost, 0.)
    r = (d * (o[x] - e) - np.where(d == 1, (Q["nt"][x] - Q["nt"][f]) * P.SWAP, cost)) / sd; return np.where(w, r, R), np.where(w, x, X)


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = C.minutes(a.m1); D = T.Data(m1); te, d, f, last, atr, out = signals(D); Q = C.prices(m1); kx = minute(Q["t"], f, last, out); ok = last >= 0; sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr)
    if a.selftest:
        C.check_sim(D, te, d, f, last, atr); rng = np.random.default_rng(3); n = 0; h = m1.close.resample("1h").last().dropna(); o, hi, lo, c = Q["px"]
        for cut in rng.integers(len(m1) // 3, len(m1), 6):
            X = D.t[cut]; q = signals(T.Data(m1.iloc[:cut])); w = te < X - np.timedelta64(8, "h"); v = q[0] < X - np.timedelta64(8, "h"); assert (te[w] == q[0][v]).all() and np.array_equal(out[w], q[5][v], equal_nan=True); n += w.sum()
        R, X, W = C.sim(Q, f, d, sd, last, COST, kx=kx)
        for i in rng.choice(np.flatnonzero(ok & (kx > 0)), 200, replace=False):        # простая запись правила
            e = o[f[i]] + (COST if d[i] == 1 else 0); z = slice(f[i], f[i] + kx[i]); bad = (lo[z].min() - e if d[i] == 1 else e - hi[z].max() - COST) <= -sd[i]; x = f[i] + kx[i]; r = (d[i] * (o[x] - e) - (COST if d[i] == -1 else 0) - ((D.nt[x] - D.nt[f[i]]) * P.SWAP if d[i] == 1 else 0)) / sd[i]
            assert (W[i] == 1) if bad else (W[i] == 3 and np.isclose(R[i], r)); q = h[(h.index >= te[i]) & (h.index < te[i] + np.timedelta64(HOURS, "h"))]; assert Q["t"][x] >= out[i] and out[i] - np.timedelta64(1, "h") in q.index.to_numpy()
        return print("без заглядывания вперёд:", n, "сигналов совпали; правило выхода: 200 сделок")
    if a.count:
        return print("сигналов", ok.sum(), "| закрылись внутрь за 6 ч", (ok & (kx > 0)).sum(), f"({np.mean(kx[ok] > 0):.0%}), по часам", np.bincount(((out - te) / np.timedelta64(1, 'h'))[ok & (kx > 0)].astype(int)).tolist())
    ex = C.prices(pd.read_pickle(a.exness)); fe, le = C.on_other(D, te, last, ex); ke = minute(ex["t"], fe, le, out); big = np.full(len(te), 1e9)
    def play(Q_, f_, la, k, tight, cost=COST, slip=0., swap=None):
        R, X, W = C.sim(Q_, f_, d, sd, la, cost, es=es if tight else big, ew=360 if tight else 0, kx=k, slip=slip, swap=swap); return C.book(te, d, f_, la, R, X), R, W
    none = np.full(len(te), -1); T0 = {n: C.stat(play(Q, f, last, none, t)[0]) for n, t in (("стоп 3 ATR", False), ("C7: 1 ATR, 6 ч", True))}; [C.line(n, s) for n, s in T0.items()]; c7 = T0["C7: 1 ATR, 6 ч"]; rng = np.random.default_rng(SEED); res = []; i = np.flatnonzero(ok)
    perm = np.array([rng.permutation(kx[i]) for _ in range(NRUN)])
    for n, tight in VARS:
        b, R, W = play(Q, f, last, kx, tight); s = C.stat(b); v = []; base = C.sim(Q, f, d, sd, last, COST, es=es if tight else big, ew=360 if tight else 0)[:2]; assert np.allclose(close_at(Q, f, d, sd, base, kx)[0], R, equal_nan=True)
        for g in range(NRUN):                                      # закрываем столько же сделок через те же минуты, но наугад
            k = none.copy(); k[i] = np.where(perm[g] <= last[i], perm[g], -1); r, x = close_at(Q, f, d, sd, base, k); v.append(C.stat(C.book(te, d, f, last, r, x))["sharpe"])
        res.append((n, tight, s, np.array(v), R, W))
    mx = np.max([(v - v.mean()) / v.std() for *_, v, _, _ in res], 0); nz = [C.noisy(Q, rng) for _ in range(10)]; R3 = play(Q, f, last, none, False)[1]
    for n, tight, s, v, R, W in res:
        p = C.pval(mx, (s["sharpe"] - v.mean()) / v.std()); C.line(n, s, f"\n      случайное закрытие: Шарп {v.mean():.2f} ± {v.std():.2f}, p с поправкой {p:.4f}"); w = ok & (W == 3); print(f"      закрыто внутрь {w.sum() / ok.sum():.0%}; без закрытия (стоп 3 ATR) эти сделки дали бы ещё {np.mean((R3 - R)[w]):+.3f}")
        st = []
        for nm, A in (("0.25 и проскальзывание 0.10", dict(q=(Q, f, last), k=kx, cost=.25, slip=.1)), ("Exness с 2023, 0.25", dict(q=(ex, fe, le), k=ke, cost=.25)), ("своп 1.89", dict(q=(Q, f, last), k=kx, swap=1.89))):
            q, k = A.pop("q"), A.pop("k"); u = C.stat(play(*q, none, True, **A)[0]); x = C.stat(play(*q, k, tight, **A)[0]); st.append(x["total"] > 0 and x["rdd"] > u["rdd"]); print(f"      {nm}: {x['total']:+.1f} отн. {x['rdd']:+.2f} (C7 {u['total']:+.1f} отн. {u['rdd']:+.2f})")
        m = sum(C.stat(play(q, f, last, kx, tight)[0])["rdd"] > C.stat(play(q, f, last, none, True)[0])["rdd"] for q in nz); K = [p <= .0125, s["rdd"] > c7["rdd"] and s["sharpe"] > c7["sharpe"], s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, st[0] and st[1], m >= 8]; print(f"      шум 3 цента: лучше C7 в {m} из 10 | условия 1–6: {''.join('+' if x else '−' for x in K)} | принято: {all(K)}")


if __name__ == "__main__":
    main()
