"""«Тихое место» (C7) без изменений на других рынках — docs/prereg/2027-01-01-quiet-other-markets.md.

    python3 tester/tools/quiet_markets.py --build ПАПКА --raw ПАПКА_С_ВЫГРУЗКАМИ      # минутки в UTC, обрезка до 2026-10-16 до любой печати
    python3 tester/tools/quiet_markets.py --dir ПАПКА --gold ictv.pkl [--count | --selftest]
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402

P.SWAP = 0.                                   # своп считаем сами, в обе стороны: до первого вызова движка, иначе он запомнит старую ставку
import early_exit as E  # noqa: E402
import idea_common as C  # noqa: E402
import quiet_c7 as Q  # noqa: E402
import three_locks as T  # noqa: E402
import turn_entry as TE  # noqa: E402

COST = dict(EURUSD=.00007, GBPUSD=.00010, USDJPY=.009, AUDUSD=.00008, USDCHF=.00010, NZDUSD=.00012, EURJPY=.012, US500=.6, US30=2.5, USTEC=1.8, XAGUSD=.03, XAUUSD=.17)       # спред с комиссией, в цене: как в new-markets
MK = [x for x in COST if x != "XAUUSD"]
GROUP = dict(валюты=MK[:7], индексы=MK[7:10], серебро=MK[10:])
SWAP, NIGHT2, HARD, SLIP = 1e-4, 2e-4, 1.5, .6          # своп за ночь в доле цены; жёсткий своп; жёсткие издержки; проскальзывание в долях издержек
START, LATE, NFLIP, SEED = np.datetime64("2017-05-08"), {"XAGUSD": np.datetime64("2017-09-11")}, 20000, 20270110     # LATE — раньше вместо минуток часовые бары
ARG = None


def build(raw, out):
    os.makedirs(out, exist_ok=True)
    for s in MK:
        r = []
        for p in sorted(glob.glob(f"{raw}/run-*/bars_{s}_M1*") + glob.glob(f"{raw}/ex/bars_{s}m_M1*")):
            if p.endswith(".zip"):
                continue
            d = pd.read_csv(p, skiprows=1, header=None, names=["time", "open", "high", "low", "close", "tv", "spread"]); d.index = pd.to_datetime(d.time, format="%Y.%m.%d %H:%M"); ex = "/ex/" in p
            if not ex:                        # время сервера IC Markets — Нью-Йорк + 7
                ny = d.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); d.index = d.index - pd.to_timedelta(7 + ((ny - d.index) / pd.Timedelta("1h")).to_numpy().round(), unit="h")
            r.append(d[d.index < ("2023-01-01" if s in ("EURUSD", "GBPUSD") and not ex else C.HOLD)][["open", "high", "low", "close", "tv"]])
        m = pd.concat(r); m = m[~m.index.duplicated()].sort_index(); assert m.index.max() < C.HOLD; m.to_pickle(f"{out}/{s}.pkl"); d = m[m.index >= START]; n = d.groupby([d.index.year, d.index.normalize()]).size(); print(f"{s:7s} {m.index[0]} .. {m.index[-1]}, минут в день по годам (медиана):", n.groupby(level=0).median().astype(int).to_dict(), flush=True)


def read(s):
    return Q.read(ARG.gold if s == "XAUUSD" else f"{ARG.dir}/{s}.pkl")


def run(D, f, d, atr, last, cost, sw, slip=0.):
    """Исполнение C7: 1 ATR первые 360 минут, потом 3 ATR, 24 часа. Своп — с обеих сторон, в доле цены входа. Наименьшего стопа нет."""
    sd = 3 * atr; R, X, _ = E.early(*D.px, D.nt, f, d, sd, np.minimum(atr, sd), 360, last, cost, slip); ok = X >= 0; R[ok] -= (D.nt[X[ok]] - D.nt[f[ok]]) * sw * D.px[0][f[ok]] / sd[ok]; return R, X


def sig(D, s):
    te, d, f, last, atr, cell = Q.signals(D); w = te >= LATE.get(s, START); return te[w], d[w], f[w], last[w], atr[w], cell[w]


def one(s):
    D = T.Data(read(s)); te, d, f, last, atr, cell = sig(D, s); c = COST[s]
    if ARG.count:
        k = last >= 0; return s, k.sum(), (te[k] < np.datetime64("2023")).sum(), (d[k] == 1).mean(), np.median(c / (3 * atr[k])), (atr[k] < 1).mean() if s == "XAUUSD" else np.nan
    def book(*a, **k):
        R, X = run(D, f, d, atr, last, *a, **k); i = TE.pick(f, R, X, last); i = i[np.isfinite(R[i])]; return i, R[i]
    i, R = book(c, SWAP); g = np.unique(D.m1.index[D.m1.index >= LATE.get(s, START)].floor("15min").to_numpy()).astype("datetime64[ns]"); gf, gl, _, ga, gc = D.window(g); ok = gl >= 0; m = {}
    for v in (1, -1):                        # случайные входы: средняя всех 15-минутных моментов того же года, часа, D1 и стороны
        r = run(D, gf, np.full(len(gf), v), ga, gl, c, SWAP)[0]; m[v] = pd.Series(r[ok]).groupby(gc[ok]).mean()
    b = pd.DataFrame(dict(sym=s, te=te[i], d=d[i], R=R, base=[m[a].get(b, np.nan) for a, b in zip(d[i], cell[i])])); z = {}
    for nm, a in (("free", (0., 0.)), ("hard", (HARD * c, NIGHT2, SLIP * c))):
        j, r = book(*a); z[nm] = pd.DataFrame(dict(sym=s, te=te[j], R=r))
    return b, z


def selftest(s):
    m = read(s); D = T.Data(m); a = sig(D, s); rng = np.random.default_rng(3); n = 0
    for cut in rng.integers(len(m) // 3, len(m), 2):
        b = sig(T.Data(m.iloc[:cut]), s); lim = m.index[cut].to_datetime64() - np.timedelta64(2, "h"); u, w = a[0] < lim, b[0] < lim; assert np.array_equal(a[0][u], b[0][w]) and np.array_equal(a[1][u], b[1][w]) and np.allclose(a[4][u], b[4][w], equal_nan=True); n += u.sum()
    te, d, f, last, atr, _ = a; c = COST[s]; R, X = run(D, f, d, atr, last, c, SWAP); o, h, l, cl = D.px
    for i in rng.choice(np.flatnonzero(last >= 0), 60, replace=False):       # простой цикл
        en = o[f[i]] + (c if d[i] == 1 else 0); q = 0 if d[i] == 1 else c; r = None
        for k in range(last[i] + 1):
            j = f[i] + k; g = atr[i] * (1 if k < 360 else 3); op = d[i] * (o[j] - en) - q; wr = (l[j] - en) if d[i] == 1 else en - h[j] - c; e = 1e-9
            if k and op <= -g + e:
                r = op; break
            if wr <= -g + e:
                r = -g; break
        r = d[i] * (cl[j] - en) - q if r is None else r; assert np.isclose((r - SWAP * o[f[i]] * (D.nt[j] - D.nt[f[i]])) / (3 * atr[i]), R[i]) and X[i] == j
    return s, n


def stat(b):
    y = b.R.groupby(b.y).sum(); eq = np.r_[0, b.sort_values("te").R.cumsum()]; return dict(n=len(b), R=b.R.mean(), e1=b.R[b.y < 2023].mean(), e2=b.R[b.y >= 2023].mean(), total=eq[-1], dd=(np.maximum.accumulate(eq) - eq).max(), years=int((y > 0).sum()), over=(b.R - b.base).mean(), by=" ".join(f"{v:+.0f}" for v in y))


def main():
    global ARG
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--build", "--raw", "--dir", "--gold")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); ARG = a = ap.parse_args()
    if a.build:
        return build(a.raw, a.build)
    with Pool(4) as p:
        res = p.map(selftest if a.selftest else one, MK + ["XAUUSD"], chunksize=1)
    if a.selftest:
        return print("без заглядывания вперёд и простым циклом (по 60 сделок):", dict(res))
    if a.count:
        return print(pd.DataFrame(res, columns=["рынок", "сигналов", "до 2023", "покупок", "издержки, R", "ATR < 1 USD"]).round(3).to_string(index=False))
    B = pd.concat([r[0] for r in res]); B["y"] = B.te.dt.year; B["mo"] = (B.y - 2017) * 12 + B.te.dt.month - 1; B = B[B.base.notna()]; F, H = (pd.concat([r[1][k] for r in res]) for k in ("free", "hard")); rng = np.random.default_rng(SEED); fl = rng.choice([-1., 1.], (NFLIP, 118)); N = B[B.sym != "XAUUSD"]
    def tt(b):                                # знаки меняются целыми месяцами, одинаково для всех рынков: рынки ходят вместе
        v = np.bincount(b.mo, b.R - b.base, 118); s = np.sqrt((v ** 2).sum()); return v.sum() / s, fl @ v / s
    rows = []
    def show(name, b, p, syms):
        s = stat(b); s.update(name=name, p=p, free=F[F.sym.isin(syms)].R.mean(), hard=H[H.sym.isin(syms)].R.sum()); rows.append(s); print(f"{name:16s} сделок {s['n']:5d}, R {s['R']:+.3f} (2017–22 {s['e1']:+.3f}, 2023–26 {s['e2']:+.3f}), итог {s['total']:+7.1f}, просадка {s['dd']:6.1f}, лет {s['years']}, сверх случайных {s['over']:+.3f}, p {p:.4f} | без издержек {s['free']:+.3f}, жёстко {s['hard']:+.1f} | {s['by']}"); return s
    t, z = tt(N); s = show("ВСЕ 11 РЫНКОВ", N, C.pval(z, t), MK); pos = int((N.groupby("sym").R.mean() > 0).sum()); K = [s["R"] > 0, s["p"] <= .05, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, pos >= 7, s["hard"] > 0]; print(f"      рынков в плюсе {pos} из 11 | условия 1–6: {''.join('+' if x else '−' for x in K)} | подтверждено: {all(K)}\n")
    for g, v in GROUP.items():
        b = N[N.sym.isin(v)]; t, z = tt(b); show(g, b, C.pval(z, t), v)
    print("\nпо рынкам, p с поправкой на 11:"); T1 = {x: tt(N[N.sym == x]) for x in MK}; mx = np.max([z for _, z in T1.values()], 0)
    for x in MK:
        s = show(x, N[N.sym == x], C.pval(mx, T1[x][0]), [x]); K = [s["p"] <= .05, s["e1"] > 0 and s["e2"] > 0, s["years"] >= 7, s["hard"] > 0]; print(f"      условия 1–4: {''.join('+' if v else '−' for v in K)}")
    b = B[B.sym == "XAUUSD"]; t, z = tt(b); print(); show("золото (сверка)", b, C.pval(z, t), ["XAUUSD"]); print("золото сверху случайных минус другие рынки:", round((b.R - b.base).mean() - (N.R - N.base).mean(), 3)); pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "pattern-data", "quiet-markets.csv"), index=False)


if __name__ == "__main__":
    main()
