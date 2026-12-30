"""Идея 1: подтверждает ли серебро выход золота из тихого места — docs/prereg/2026-12-30-silver-confirm.md.

    python3 tester/tools/silver_confirm.py --m1 ic.pkl --silver bars_XAGUSD_H1.csv --exness ex.pkl [--count | --selftest]
ic.pkl — минутки IC Markets XAUUSD в UTC (open high low close tv), ex.pkl — минутки Exness в UTC; серебро — H1 IC Markets во времени сервера.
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

COST, NPERM, NRUN, SEED = .17, 10000, 1000, 20270102


def silver(path):
    s = pd.read_csv(path, skiprows=1, header=None, usecols=range(6), names=["time", "open", "high", "low", "close", "tv"]); u = pd.DatetimeIndex(pd.to_datetime(s.time, format="%Y.%m.%d %H:%M"))
    ny = u.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); s.index = u - pd.to_timedelta(7 + ((ny - u) / pd.Timedelta("1h")).to_numpy().round(), unit="h"); s = s[s.index < C.HOLD].drop(columns="time"); return s[~s.index.duplicated()].sort_index()


def signals(D, ag):
    """Сигналы C7 и состояние серебра: +1 — вышло в ту же сторону, 0 — внутри, −1 — вышло в другую, nan — нет баров."""
    e, s, _ = HL.events(D, 60); e = e[e.kind == 1].reset_index(drop=True); bt = pd.DatetimeIndex(s["b"].index); i0, j = e.i0.to_numpy(), e.bar.to_numpy(); d = e.d.to_numpy().astype(np.int64)
    a = ag.reindex(bt); H, L, K = (a[x].to_numpy() for x in ("high", "low", "close")); hi = np.array([H[i - HL.N + 1:i + 1].max() for i in i0]); lo = np.array([L[i - HL.N + 1:i + 1].min() for i in i0]); c = K[j]
    z = np.where(np.isfinite(hi + lo + c), np.where(c > hi, 1, np.where(c < lo, -1, 0)) * d, np.nan); te = e.te.to_numpy().astype("datetime64[ns]"); f, last, _, atr, cell = D.window(te)
    return te, d, f, last, atr, cell, z


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--silver", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = C.minutes(a.m1); ag = silver(a.silver); D = T.Data(m1); te, d, f, last, atr, cell, z = signals(D, ag); ok = (last >= 0) & np.isfinite(z); y = pd.DatetimeIndex(te).year
    if a.selftest:
        C.check_sim(D, te, d, f, last, atr); rng = np.random.default_rng(3); n = 0
        for cut in rng.integers(len(m1) // 3, len(m1), 6):
            X = D.t[cut]; q = signals(T.Data(m1.iloc[:cut]), ag[ag.index + pd.Timedelta("1h") <= X]); w = te < X - np.timedelta64(2, "h"); v = q[0] < X - np.timedelta64(2, "h"); assert w.sum() == v.sum() and (te[w] == q[0][v]).all() and np.array_equal(z[w], q[6][v], equal_nan=True); n += w.sum()
        return print("без заглядывания вперёд:", n, "сигналов совпали на обрезанных данных")
    if a.count:
        print("серебро H1:", ag.index[0], "…", ag.index[-1], len(ag), "баров; по годам", ag.groupby(ag.index.year).size().to_dict()); g = pd.DataFrame(dict(h=pd.Series(D.X.F.c, index=pd.DatetimeIndex(D.Ft)), s=ag.close)).dropna(); r = np.log(g).diff(); print("связь часовых ходов:", {k: round(v.h.corr(v.s), 2) for k, v in r.groupby(r.index.year)})
        print("сигналов", int((last >= 0).sum()), "без серебра", int((last >= 0).sum() - ok.sum()), "| вместе", int((ok & (z == 1)).sum()), "внутри", int((ok & (z == 0)).sum()), "в другую сторону", int((ok & (z == -1)).sum())); return print(pd.crosstab(y[ok], z[ok]).T.to_string())
    Q = C.prices(m1); sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr); yes = ok & (z == 1); no = ok & (z != 1); run = lambda Q_, f_, la, cost, sl=0., sw=None: C.sim(Q_, f_, d, sd, la, cost, es=es, ew=360, slip=sl, swap=sw)
    R, X, _ = run(Q, f, last, COST); base = C.stat(C.book(te, d, f, last, R, X, ok)); B = C.book(te, d, f, last, R, X, yes); s = C.stat(B); C.line("C7, все сигналы", base); C.line("серебро вместе", s); C.line("серебро не вышло", C.stat(C.book(te, d, f, last, R, X, no)))
    grp = pd.Series(np.arange(len(te))[ok]).groupby([y[ok], d[ok]]).apply(np.asarray); rng = np.random.default_rng(SEED); diff = R[yes].mean() - R[no].mean(); lab = yes.astype(float); nd, nr, ns = [], [], []
    for g in range(NPERM):                                         # серебро угадывает наугад: метки перемешаны внутри года и стороны
        q = lab.copy()
        for i in grp:
            q[i] = rng.permutation(q[i])
        q = q == 1; nd.append(R[q].mean() - R[ok & ~q].mean())
        if g < NRUN:
            t = C.stat(C.book(te, d, f, last, R, X, q)); nr.append(t["rdd"]); ns.append(t["sharpe"])
    p, pr, ps = C.pval(nd, diff), C.pval(nr, s["rdd"]), C.pval(ns, s["sharpe"]); se = np.sqrt(R[yes].var() / yes.sum() + R[no].var() / no.sum()); dd = {k: R[yes & m].mean() - R[no & m].mean() for k, m in (("2017–22", y < 2023), ("2023–26", y >= 2023), ("покупки", d == 1), ("продажи", d == -1))}
    print(f"\nвсе сигналы: вместе {R[yes].mean():+.3f} ({yes.sum()}), не вместе {R[no].mean():+.3f} ({no.sum()}), разница {diff:+.3f} ± {se:.3f}, p = {p:.4f}; по частям", {k: round(v, 3) for k, v in dd.items()}); print(f"против случайного отбора той же величины: отн. p = {pr:.3f} (в среднем {np.mean(nr):.2f}), Шарп p = {ps:.3f} (в среднем {np.mean(ns):.2f})")
    st = {}; ex = C.prices(pd.read_pickle(a.exness)); fe, le = C.on_other(D, te, last, ex)
    for nm, q in (("спред 0.25, проскальзывание 0.10", (Q, f, last, .25, .1)), ("Exness с 2023, спред 0.25", (ex, fe, le, .25)), ("своп 1.89", (Q, f, last, COST, 0., 1.89))):
        r, x, _ = run(*q); u, v = (C.stat(C.book(te, d, q[1], q[2], r, x, m)) for m in (ok, yes)); st[nm] = v["total"] > 0 and v["rdd"] > u["rdd"]; print(f"{nm}: C7 {u['total']:+.1f} отн. {u['rdd']:+.2f}; серебро вместе {v['total']:+.1f} отн. {v['rdd']:+.2f}")
    K = [p <= .0125, s["rdd"] > base["rdd"] and s["sharpe"] > base["sharpe"], dd["2017–22"] > 0 and dd["2023–26"] > 0, s["years"] >= 7, st["спред 0.25, проскальзывание 0.10"] and st["Exness с 2023, спред 0.25"]]; print("условия 1–5:", "".join("+" if k else "−" for k in K), "| принято:", all(K))


if __name__ == "__main__":
    main()
