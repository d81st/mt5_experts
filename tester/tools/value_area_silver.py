"""Выход из вчерашней зоны объёма на серебре: правило value_area.py без изменений — docs/prereg/2026-12-30-value-area-silver.md.

    python3 tester/tools/value_area_silver.py --build out.pkl bars_XAGUSD_M1.csv [ещё.csv] [--exness]     # минутки в UTC, обрезка до 2026-10-16 до любой печати
    python3 tester/tools/value_area_silver.py --silver ag.pkl --exag agex.pkl --gold ic.pkl [--costs | --count | --selftest]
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
import value_area as V  # noqa: E402

GOLD_MIN, SILVER_MIN = P.MIN_STOP, .01       # наименьший стоп: 1 USD у золота — это около 0.01 USD у серебра (отношение цен 70–100)
START = pd.Timestamp("2017-09-11")             # с этой недели есть полные минутки серебра
COMM = .007                                   # IC Markets: 7 USD туда-обратно на лот, лот XAGUSD 1000 унций
SWAP = dict(ic=.0062 / 72, ex=.022 / 72)      # своп покупок за ночь, доля цены: 6.2 и 22 пункта при медианной цене 2026 года 72
STRESS, SLIP = 1.5, .6                        # стресс в долях издержек — как у золота: 0.25 / 0.17 и 0.10 / 0.17
NRUN, SEED, NEAR = 1000, 20270106, np.timedelta64(3, "h")
G = {}


def build(out, files, exness):
    r = []
    for p in files:
        pt = float(open(p).readline().split("point=")[1]); d = pd.read_csv(p, skiprows=1, header=None, names=["time", "open", "high", "low", "close", "tv", "spread"]); d.index = pd.to_datetime(d.time, format="%Y.%m.%d %H:%M"); d = d.drop(columns="time"); d["spread"] *= pt
        if not exness:                        # время сервера IC Markets — Нью-Йорк + 7
            ny = d.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); d.index = d.index - pd.to_timedelta(7 + ((ny - d.index) / pd.Timedelta("1h")).to_numpy().round(), unit="h")
        r.append(d[d.index < C.HOLD])
    m = pd.concat(r); m = m[~m.index.duplicated()].sort_index(); m.to_pickle(out); print(len(m), m.index[0], m.index[-1]); print(m.groupby(m.index.year).size().to_dict())


def year_costs(m, br):
    """Издержки года, USD на унцию. IC Markets: две медианы наименьшего спреда минуты + комиссия. Exness: 90 % наименьшего спреда минуты, комиссии нет. Своп покупок — доля медианной цены года."""
    g = m.groupby(m.index.year); return pd.DataFrame(dict(cost=2 * g.spread.median() + COMM if br == "ic" else g.spread.quantile(.9), swap=g.close.median() * SWAP[br]))


def ysim(Q, f, d, sd, last, K, es, mult=1., slip=0., swap=1.):
    """C.sim с издержками своего года."""
    y = pd.DatetimeIndex(Q["t"][np.minimum(f, len(Q["t"]) - 1)]).year.to_numpy(); R, X = np.full(len(f), np.nan), np.full(len(f), -1)
    for v in np.unique(y):
        i = np.flatnonzero((y == v) & (last >= 0))
        if len(i):
            c = K.cost[v]; R[i], X[i], _ = C.sim(Q, f[i], d[i], sd[i], last[i], c * mult, es=es[i], ew=360, slip=slip * c, swap=K.swap[v] * swap)
    return R, X


def _pool(a):
    s, i = a; Q, f, last, atr = G["Q"], G["f"], G["last"], G["atr"]; P.MIN_STOP = SILVER_MIN; return ysim(Q, f[i], np.full(len(i), s), np.maximum(3 * atr[i], SILVER_MIN), last[i], G["K"], E.esd(1., atr[i]))[0]


def rule(m1):
    D = T.Data(m1); e = V.signals(D, V.levels(D)); e = e[e.k == 0].reset_index(drop=True); te = e.te.to_numpy().astype("datetime64[ns]"); return D, te, e.d.to_numpy().astype(np.int64), *D.window(te)


def gold_book(path):
    """Сделки того же правила на золоте, как в value_area.py: вход, выход, сторона, результат."""
    P.MIN_STOP = GOLD_MIN; y0, C.Y0 = C.Y0, T.Y0; m = C.minutes(path); D, te, d, f, last, _, atr, _ = rule(m); Q = C.prices(m); R, X, _ = C.sim(Q, f, d, np.maximum(3 * atr, GOLD_MIN), last, V.COST, es=E.esd(1., atr), ew=360); b = C.book(te, d, f, last, R, X); b["tx"] = Q["t"][X[b.i]]; P.MIN_STOP = SILVER_MIN; C.Y0 = y0; return b


def near(b, g):
    """Сделка серебра рядом с золотой той же стороны: золотая открыта в момент входа или вход в пределах 3 часов."""
    te, gt, gx = b.te.to_numpy(), g.te.to_numpy(), g.tx.to_numpy(); return np.array([(((gt <= t) & (gx >= t)) | (np.abs(gt - t) <= NEAR))[g.d.to_numpy() == s].any() for t, s in zip(te, b.d)])


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--build", "--silver", "--exag", "--gold")]; ap.add_argument("files", nargs="*"); [ap.add_argument(x, action="store_true") for x in ("--exness", "--costs", "--count", "--selftest")]; a = ap.parse_args()
    if a.build:
        return build(a.build, a.files, a.exness)
    m1 = C.minutes(a.silver); ex = C.minutes(a.exag); K = year_costs(m1, "ic"); KE = year_costs(ex, "ex")
    if a.costs:
        for nm, m, k in (("IC Markets", m1, K), ("Exness", ex, KE)):
            print(nm); print(m.groupby(m.index.year).agg(цена=("close", "median"), спред_мин=("spread", "median"), спред_ср=("spread", "mean"), спред_90=("spread", lambda x: x.quantile(.9))).join(k).round(4).to_string())
        return
    P.MIN_STOP = SILVER_MIN; C.Y0 = START; D, te, d, f, last, _, atr, cell = rule(m1); sd = np.maximum(3 * atr, SILVER_MIN); es = E.esd(1., atr)
    if a.selftest:
        rng = np.random.default_rng(3); n = 0
        for cut in rng.integers(len(m1) // 3, len(m1), 4):
            X = D.t[cut]; x = rule(m1.iloc[:cut]); w, v = te < X - np.timedelta64(2, "h"), x[1] < X - np.timedelta64(2, "h"); assert np.array_equal(te[w], x[1][v]) and np.array_equal(d[w], x[2][v]); n += w.sum()
        g = gold_book(a.gold); s = C.stat(g); assert s["n"] == 1161 and abs(s["total"] - 72.4) < .05, s                                     # золото этим же кодом — прежние сделки
        R, X = ysim(C.prices(m1), f, d, sd, last, K, es); i = rng.choice(np.flatnonzero(last >= 0), 200, replace=False); o, h, l, c = D.px; nt = D.nt
        for q in i:                                                                                                                    # исполнение простым циклом
            k = K.loc[pd.Timestamp(D.t[f[q]]).year]; s = d[q]; e = o[f[q]] + (k.cost if s == 1 else 0.); ad = 0. if s == 1 else k.cost; out = None
            for z in range(last[q] + 1):
                j = f[q] + z; w = es[q] if z < 360 else sd[q]; bad = l[j] - e if s == 1 else e - h[j] - ad
                if bad <= -w + 1e-9:
                    out = min(s * (o[j] - e) - ad, -w) if z else -w; break
            out = s * (c[j] - e) - ad if out is None else out; out -= (nt[j] - nt[f[q]]) * k.swap * (s == 1); assert np.isclose(out / sd[q], R[q]) and X[q] == j, (q, out / sd[q], R[q])
        return print("без заглядывания вперёд:", n, "сигналов; золото тем же кодом: 1161 сделка, +72.4; простым циклом: 200 сделок")
    ok = last >= 0
    if a.count:
        r = pd.concat([x.close.resample("1h").last().pct_change() for x in (m1, C.minutes(a.gold))], axis=1).dropna(); r = r[r.index >= START]
        return print("сигналов", int(ok.sum()), "| покупок", int((ok & (d == 1)).sum()), "| по годам", pd.Series(pd.DatetimeIndex(te[ok]).year).value_counts().sort_index().to_dict(), "| ATR H1 по годам", {int(k): round(float(v), 3) for k, v in pd.Series(atr[ok]).groupby(pd.DatetimeIndex(te[ok]).year).median().items()}, "| стоп упёрся в наименьший", int((ok & (atr < SILVER_MIN)).sum()), "| издержки, доля 3 ATR", round(float(np.median(K.cost.reindex(pd.DatetimeIndex(te[ok]).year).to_numpy() / sd[ok])), 3), "| связь часовых ходов с золотом", round(float(r.corr().iloc[0, 1]), 2))
    rng = np.random.default_rng(SEED); Q = C.prices(m1); pr = C.pool(D); G.update(Q=Q, K=K, **pr); i = np.flatnonzero(pr["last"] >= 0); parts = np.array_split(i, 40)
    with Pool(4) as p:
        z = p.map(_pool, [(s, x) for s in (1, -1) for x in parts], chunksize=1)
    RP = {s: np.full(len(pr["last"]), np.nan) for s in (1, -1)}; RP[1][i] = np.concatenate(z[:40]); RP[-1][i] = np.concatenate(z[40:]); ii = C.draw(pr, cell, NRUN, rng)
    R, X = ysim(Q, f, d, sd, last, K, es); b = C.book(te, d, f, last, R, X); s = C.stat(b); g = gold_book(a.gold); w = near(b, g)

    def rnd(b):
        j = b.i.to_numpy(); return np.nanmean(np.where(d[j][:, None] == 1, RP[1][ii[j]], RP[-1][ii[j]]), 0)
    v = rnd(b); p1 = C.pval(v, s["R"]); C.line("выход из зоны, серебро", s, f"\n      случайные входы {v.mean():+.3f} ± {v.std():.3f}, p {p1:.4f}"); st = []; EQ = C.prices(ex); fe, le = C.on_other(D, te, last, EQ)
    for nm, q in (("IC, стресс", (Q, f, last, K, STRESS, SLIP)), ("Exness с 2023", (EQ, fe, le, KE)), ("IC, своп как у Exness", (Q, f, last, K, 1., 0., SWAP["ex"] / SWAP["ic"])), ("IC совсем без издержек", (Q, f, last, K, 0., 0., 0.))):
        r, x = ysim(q[0], q[1], d, sd, q[2], q[3], es, *q[4:]); y = C.stat(C.book(te, d, q[1], q[2], r, x)); st.append(y["total"] > 0); print(f"      {nm}: сделок {y['n']}, {y['total']:+.1f}, отн. {y['rdd']:+.2f}")
    print("      покупки / продажи:", b.groupby("d").R.agg(["size", "mean", "sum"]).round(3).to_dict("index"))
    K1 = [p1 <= .05, s["R"] > 0, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, st[0] and st[1]]; print(f"      условия 1–5: {''.join('+' if x else '−' for x in K1)} | правило на серебре: {'прошло' if all(K1) else 'не прошло'}")
    print("\nСделки серебра рядом с золотыми той же стороны"); sn, sf = C.stat(b[w]), C.stat(b[~w]); C.line("рядом с золотом", sn); C.line("без золота", sf); u = rnd(b[~w]); p2 = C.pval(u, sf["R"]); print(f"      доля рядом {w.mean():.0%}; случайные входы для «без золота» {u.mean():+.3f} ± {u.std():.3f}, p {p2:.4f}")
    ma, mb = (np.bincount(x.mo, x.R, 118) for x in (b, g)); print("      связь по месяцам с золотом:", round(float(np.corrcoef(ma, mb)[0, 1]), 2)); K2 = p2 <= .05 and sf["e1"] > 0 and sf["e2"] > 0; print("      условие 6 (своё, без золота):", "+" if K2 else "−")


if __name__ == "__main__":
    main()
