"""«Запертые» (кто сидит в убытке) и сборка находок без Alchemist — docs/prereg/2026-12-29-trapped.md.

    pip install numba
    python3 tester/tools/trapped.py --m1 ictv.pkl [--count | --selftest]     (ictv.pkl собирает hidden_liq.py)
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
import hidden_liq as HL  # noqa: E402
import net_m5_hour as NM  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import spring as SP  # noqa: E402
import strong_break as SB  # noqa: E402
import three_locks as T  # noqa: E402
from stretch_index import stretch  # noqa: E402

TFS, NAME, Y0 = T.TFS, T.NAME, T.Y0
WIN, HALF = 4140, 1380                    # минут в памяти (3 торговых дня) и полураспад (1 день)
N, WAIT, DAYS, MEM = 6, 24, 20, 60
QX = .25                                  # доля «самых запертых»; боль — убыток не ниже медианы за 60 дней
KINDS = ("сдача запертых", "то же, запертых мало", "запертые выходят в ноль", "то же, запертых мало (ноль)")
CTL = {0: 1, 2: 3}
HZ, NRUN, NPERM, SEED = HL.HZ, 300, 5000, 20261229
BRICKS = ("тихое место H1", "пробой уровня H1", "сжатая пружина 5R", "«сеть» M5, 1 час")
D = None


@njit(cache=False)
def pain(end, p, w, s, P0, win, half):
    """На закрытии бара: убыток вошедших покупателей и продавцов, то же без учёта стороны, средняя цена входа тех, кто в убытке."""
    n = len(end); O = np.zeros((n, 6)); dec = .5 ** (1. / half); f = dec ** np.arange(win)
    for q in range(n):
        e = end[q]; c = P0[q]; tot = b = sl = b0 = s0 = mb = wb = ms = ws = 0.
        for k in range(min(win, e + 1)):
            j = e - k; x = w[j] * f[k]
            if not x > 0:
                continue
            tot += x; g = p[j] - c
            if g > 0:
                b0 += x * g
                if s[j] > 0:
                    b += x * g; mb += x * p[j]; wb += x
            else:
                s0 -= x * g
                if s[j] < 0:
                    sl -= x * g; ms += x * p[j]; ws += x
        if tot > 0:
            O[q] = (b / tot, sl / tot, b0 / tot, s0 / tot, mb / wb if wb > 0 else np.nan, ms / ws if ws > 0 else np.nan)
    return O


def weights(D):
    """Вес минуты: активность к обычной для этого часа (20 прошлых дней) × доля тела свечи; сторона — знак минуты."""
    m = D.m1; g = m.tv.groupby([D.day, D.hr]).median(); u = g.unstack().shift().rolling(DAYS, min_periods=5).median()
    use = u.stack(future_stack=True).reindex(pd.MultiIndex.from_arrays([D.day, D.hr])).to_numpy(); o, h, l, c = D.px
    w = m.tv.to_numpy() / use * np.abs(c - o) / np.maximum(h - l, .01); return np.where(np.isfinite(w), w, 0.), np.sign(c - o), (h + l + c) / 3


def state(D, tf):
    m = D.m1; k = m.index.floor(f"{tf}min"); b = m.groupby(k).agg({"open": "first", "high": "max", "low": "min", "close": "last"}); te = (b.index + pd.Timedelta(minutes=tf)).to_numpy().astype("datetime64[ns]")
    end = np.searchsorted(D.t, te) - 1; w, s, p = weights(D); C = b.close.to_numpy(); O = pain(end, p, w, s, C, WIN, HALF); atr = D.X.at(te)[2]
    side = np.where(O[:, 2] > O[:, 3], 1, -1)                       # 1 — в убытке покупатели, −1 — продавцы
    all_ = np.where(side == 1, O[:, 2], O[:, 3]); own = np.where(side == 1, O[:, 0], O[:, 1]); L = all_ / atr; X = np.where(all_ > 0, 2 * own / np.maximum(all_, 1e-9), np.nan)
    r = pd.Series(X).rolling(MEM * 23 * 60 // tf, min_periods=MEM * 23 * 30 // tf); hi, lo = r.quantile(1 - QX).shift().to_numpy(), r.quantile(QX).shift().to_numpy()
    med = pd.Series(L).rolling(MEM * 23 * 60 // tf, min_periods=MEM * 23 * 30 // tf).median().shift().to_numpy()
    return dict(b=b, te=te, C=C, H=b.high.to_numpy(), L_=b.low.to_numpy(), side=side, L=L, X=X, M=np.where(side == 1, O[:, 4], O[:, 5]), atr=atr, pain=L >= med, many=X >= hi, few=X <= lo)


@njit(cache=False)
def scan(H, L, C, side, pn, M, many, few, hh, ll):
    out = []; n = len(C); last = [-10 ** 9, -10 ** 9]; arm = [-1, -1]
    for i in range(n):
        for k in range(2):                                        # выход в ноль: цена вернулась к средней цене входа запертых
            a = arm[k]
            if a >= 0:
                if i - a > WAIT:
                    arm[k] = -1
                elif (H[i] >= M[a]) if side[a] == 1 else (L[i] <= M[a]):
                    out.append((i, -side[a], 2 + k, a)); arm[k] = -1
        if not pn[i]:
            continue
        k = 0 if many[i] else (1 if few[i] else -1)
        if k < 0:
            continue
        if (C[i] < ll[i] if side[i] == 1 else C[i] > hh[i]) and i - last[k] >= N:
            out.append((i, -side[i], k, i)); last[k] = i
        if arm[k] < 0 and np.isfinite(M[i]):
            arm[k] = i
    return out


def events(D, tf, st=None):
    s = st or state(D, tf); hh = pd.Series(s["H"]).rolling(N).max().shift().to_numpy(); ll = pd.Series(s["L_"]).rolling(N).min().shift().to_numpy()
    e = pd.DataFrame(scan(s["H"], s["L_"], s["C"], s["side"], s["pain"], s["M"], s["many"], s["few"], hh, ll), columns=["bar", "d", "kind", "a"]); i, a, d = e.bar.to_numpy(), e.a.to_numpy(), e.d.to_numpy()
    e["te"] = s["te"][i]; e["far"] = np.where(e.kind < 2, np.where(d == 1, ll[i], hh[i]), s["M"][a] - d * s["atr"][a])
    return e[e.te >= Y0].sort_values(["te", "kind"], kind="stable").reset_index(drop=True), s


def pool_of(D):
    gt = np.unique(D.m1.index[D.m1.index >= Y0].floor("15min").to_numpy()).astype("datetime64[ns]"); f, last, _, atr, c = D.window(gt); ok = np.flatnonzero(last >= 0)
    return gt, f, last, atr, c, pd.Series(ok).groupby(c[ok]).apply(np.asarray)


def draw(pool, cell, rng):
    return np.array([pool[c][rng.integers(0, len(pool[c]), NRUN)] if c in pool.index else np.zeros(NRUN, int) for c in cell])


def work(tf):
    if tf == 0:
        return bricks()
    rng = np.random.default_rng(SEED + tf); e, s = events(D, tf); X = D.X; te = e.te.to_numpy(); d = e.d.to_numpy(); kind = e.kind.to_numpy(); gt, gf, gl, ga, gc, pool = pool_of(D)
    gw = X.fwd(gt); base = pd.DataFrame(gw).groupby(gc).mean(); f, last, d1, atr, cell = D.window(te); ex = d[:, None] * (X.fwd(te) - base.reindex(cell).to_numpy()); t_ = pd.DatetimeIndex(te); y = t_.year.to_numpy(); mo = y * 12 + t_.month.to_numpy() - 2017 * 12 - 1; rows, M, notes = [], [], []
    for k, kn in enumerate(KINDS):
        for dm in ("все", "по D1"):
            for i, h in enumerate(HZ):
                z = (kind == k) & ((d1 == d) | (dm == "все")) & np.isfinite(ex[:, i]); v = ex[z, i]; M.append(np.bincount(mo[z], v, 118)); rows.append(dict(tf=NAME[tf], kind=kn, dir=dm, h=h, n=len(v), edge=v.mean(), e1722=v[y[z] < 2023].mean(), e2326=v[y[z] >= 2023].mean()))
    for k, c in CTL.items():                                        # запертых много минус запертых мало: добавляет ли знание стороны что-то сверх самого хода цены
        for i, h in enumerate(HZ):
            g = np.zeros((118, 4)); 
            for q, kk in enumerate((k, c)):
                z = (kind == kk) & np.isfinite(ex[:, i]); g[:, 2 * q] = np.bincount(mo[z], ex[z, i], 118); g[:, 2 * q + 1] = np.bincount(mo[z], minlength=118)
            b = g[rng.integers(0, 118, (4000, 118))].sum(1); b = b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]; a = g.sum(0); notes.append(f"{NAME[tf]:4s}{KINDS[k]:26s} много минус мало, {h:2d} ч: {a[0] / a[1] - a[2] / a[3]:+.3f} ATR (95 % {np.quantile(b, .025):+.3f} … {np.quantile(b, .975):+.3f})")
    ii = draw(pool, cell, rng); res = []
    for xn, sd, tp in HL.exits(D, e, f, atr):
        R, XX = D.run(f, d, sd, tp, last); V = [(k, dm, T.book(e, f, R, XX, (kind == k) & ((d1 == d) | (dm == "все")))) for k in range(4) for dm in ("все", "по D1")]
        u = np.unique(np.concatenate([b.i for *_, b in V])); pos = np.full(len(e), -1); pos[u] = np.arange(len(u)); g = ii[u].ravel()
        G = D.run(gf[g], np.repeat(d[u], NRUN), np.maximum(np.repeat(sd[u] / atr[u], NRUN) * ga[g], P.MIN_STOP), np.repeat(tp[u], NRUN), gl[g])[0].reshape(-1, NRUN)
        for k, dm, b in V:
            v = np.nanmean(G[pos[b.i]], 0); res.append(dict(tf=tf, k=k, dir=dm, exit=xn, book=b, rnd=v.mean(), z=(v - v.mean()) / v.std(), o=(b.R.mean() - v.mean()) / v.std()))
    return rows, np.array(M), notes, res


def brick_events(D):
    """Четыре находки со своими прежними правилами: события, стоп, тейк, длина в минутах."""
    out = {}
    q = HL.events(D, 60)[0]; q = q[q.kind == 1].reset_index(drop=True); out[BRICKS[0]] = (q, 3, np.inf, 24)
    v = SB.events(D, D.bars(60)); v = v[v.kind == 0].reset_index(drop=True); out[BRICKS[1]] = (v, 3, np.inf, 24)
    F = D.X.F; IR = stretch(F); g = SP.signals(F, D.X.d1, IR); g = pd.DataFrame(g, columns=["j", "d", "hi", "lo"]); g = g[g.j + 1 < F.n]; g["te"] = D.Ft[g.j.to_numpy() + 1]; g["far"] = np.where(g.d == 1, g.lo - .2, g.hi + .2); out[BRICKS[2]] = (g[g.te >= Y0].reset_index(drop=True), 0, 5., 120)
    n = NM.signals(D.m1); n = n[n.te >= Y0].reset_index(drop=True); n = n[D.X.at(n.te.to_numpy())[1] == n.d.to_numpy()].reset_index(drop=True); out[BRICKS[3]] = (n, 1, np.inf, 1)
    return out


def length(D, te, f, last, hours):
    if hours == 24:
        return last
    if hours == 1:
        return SB.hour(D, f, last)
    kb = np.searchsorted(D.Ft, te, side="right") - 1; k = np.minimum(kb + hours, len(D.Ft) - 1); return np.where((last < 0) | (kb + hours >= len(D.Ft)), -1, np.searchsorted(D.t, D.Ft[k]) - 1 - f)


def sharpe(x):
    return x.mean(-1) / x.std(-1) * np.sqrt(12)


def bricks():
    """Сборка: четыре находки портфелем и «тихое место» в связке с другими находками."""
    rng = np.random.default_rng(SEED); gt, gf, gl, ga, gc, pool = pool_of(D); E = brick_events(D); gd = {h: length(D, gt, gf, gl, h) for h in (1, 24, 120)}; out = {}; keepq = None
    for nm, (e, mult, tp, hrs) in E.items():
        te = e.te.to_numpy(); d = e.d.to_numpy(); f, last, d1, atr, cell = D.window(te); la = length(D, te, f, last, hrs)
        sd = np.maximum(mult * atr if mult else np.maximum(d * (D.px[0][f] - e.far.to_numpy()), atr), P.MIN_STOP); tpv = np.full(len(e), tp); all_ = np.ones(len(e), bool); R, X = D.run(f, d, sd, tpv, la, .17); b = T.book(e, f, R, X, all_); b25 = T.book(e, f, *D.run(f, d, sd, tpv, la, .25), all_)
        i = b.i.to_numpy(); ii = draw(pool, cell[i], rng); g = ii.ravel(); G = D.run(gf[g], np.repeat(d[i], NRUN), np.maximum(np.repeat(sd[i] / atr[i], NRUN) * ga[g], P.MIN_STOP), np.repeat(tpv[i], NRUN), gd[hrs][g], .17)[0].reshape(-1, NRUN); G = np.nan_to_num(G)
        out[nm] = dict(b=b, b25=b25, rnd=G)
        if nm == BRICKS[0]:
            keepq = (e, f, R, X, d, te)
    e, f, R, X, d, te = keepq; v = E[BRICKS[1]][0]; same = np.zeros(len(e), bool); h = np.timedelta64(6, "h")
    for s in (1, -1):
        t = np.sort(v.te.to_numpy()[v.d == s]); j = np.searchsorted(t, te, side="right") - 1; same |= (d == s) & (j >= 0) & ((te - t[np.maximum(j, 0)]) < h)
    s = state(D, 60); k = np.searchsorted(s["te"], te, side="right") - 1; trap = (s["side"][k] == -d) & (s["X"][k] >= 1.)
    IR = stretch(D.X.F); kb = np.searchsorted(D.Ft, te, side="right") - 2; calm = np.where(d == 1, IR[1][kb], IR[-1][kb]) < .75
    V = [("вместе с пробоем уровня (6 ч)", same), ("на другой стороне запертые", trap), ("ход не растянут", calm)]; Q, o, bk = [], [], []
    for _, m in V:
        b = T.book(e, f, R, X, m); z = np.array([T.book(e, f, R, X, rng.permutation(m)).R.mean() for _ in range(1000)]); Q.append((z - z.mean()) / z.std()); o.append((b.R.mean() - z.mean()) / z.std()); bk.append((b, T.book(e, f, R, X, ~m)))
    mx = np.max(Q, 0); return out, [(n, b, c, (np.sum(mx >= x) + 1) / 1001) for (n, _), (b, c), x in zip(V, bk, o)]


def selftest(tf):
    m1 = D.m1; full = events(D, tf)[0]; rng = np.random.default_rng(3); tot = 0; c = ["te", "d", "kind", "far"]
    for cut in rng.integers(len(D.t) // 3, len(D.t), 3):
        X = D.t[cut]; q = T.Data(m1.iloc[max(0, cut - 260 * 1380):cut]); warm = X - np.timedelta64(120, "D"); a, b = (x[(x.te < X) & (x.te > warm)][c].sort_values(c).reset_index(drop=True) for x in (full, events(q, tf)[0])); tot += len(a)
        assert len(a) == len(b) and (a.te == b.te).all() and np.allclose(a.drop(columns="te").to_numpy(float), b.drop(columns="te").to_numpy(float)), (X, tf, len(a), len(b))
    # боль — простым циклом
    if tf == 60:
        w, s, p = weights(D); x = state(D, 60)
        for i in rng.integers(5000, len(x["C"]), 40):
            e = np.searchsorted(D.t, x["te"][i]) - 1; j = np.arange(e - WIN + 1, e + 1); ww = w[j] * .5 ** ((e - j) / HALF); g = (p[j] - x["C"][i]) * x["side"][i]; z = g > 0
            L = (ww * g)[z].sum() / ww.sum() / x["atr"][i]; O = (ww * g)[z & (s[j] == x["side"][i])].sum() * 2 / (ww * g)[z].sum(); assert np.allclose([L, O], [x["L"][i], x["X"][i]]), (L, x["L"][i], O, x["X"][i])
    return f"{NAME[tf]}: {tot} событий совпали на обрезанных данных"


def count(tf):
    e, s = events(D, tf); d1 = D.window(e.te.to_numpy())[2]; ok = s["te"] >= Y0
    return f"{NAME[tf]} " + str({k: (int((e.kind == i).sum()), int(((e.kind == i) & (e.d == d1)).sum())) for i, k in enumerate(KINDS)}) + f" | боль: {s['pain'][ok].mean():.0%} баров, медиана {np.nanmedian(s['L'][ok]):.2f} ATR; доля запертых (1 = поровну): {np.round(np.nanquantile(s['X'][ok], [.05, .25, .5, .75, .95]), 2)}"


def main():
    global D
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = T.Data(m1)
    if a.selftest or a.count:
        with Pool(4) as p:
            print("\n".join(p.map(selftest if a.selftest else count, (5, 15, 30, 60), chunksize=1)))
        if a.count:
            print({k: len(v[0]) for k, v in brick_events(D).items()})
        return
    with Pool(4) as p:
        out = dict(zip((5, 0, 15, 30, 60), p.map(work, (5, 0, 15, 30, 60), chunksize=1)))
    rng = np.random.default_rng(SEED); df = pd.DataFrame([r for tf in TFS for r in out[tf][0]]); M = np.concatenate([out[tf][1] for tf in TFS]); sd = np.sqrt((M ** 2).sum(1)); t = M.sum(1) / sd; mx = np.abs(rng.choice([-1, 1], (NPERM, M.shape[1])) @ M.T / sd).max(1)
    df["t"] = t; df["p"] = [(np.sum(mx >= abs(x)) + 1) / (NPERM + 1) for x in t]; df.to_csv("tester/results/pattern-data/trapped-map.csv", index=False); pd.set_option("display.width", 220)
    print(f"## 1. Карта: {len(df)} тестов, порог |t| {np.quantile(mx, .95):.2f}; сдвиг в ATR H1 сверх обычного, издержки ≈ {.25 / np.nanmedian(D.X.atr):.3f}"); print(df.pivot_table(index=["tf", "kind", "dir"], columns="h", values=["edge", "t"], sort=False).round(3).to_string())
    print("лучшие по |t|:"); print(df.reindex(df.t.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False)); print(); [print("\n".join(out[tf][2])) for tf in TFS]
    res = [r for tf in TFS for r in out[tf][3]]; test = [r for r in res if r["k"] in CTL]; mx = np.max([r["z"] for r in test], 0); ctl = {(r["tf"], r["k"], r["dir"], r["exit"]): r["book"].R.mean() for r in res}; rows = []
    for r in res:
        s = PC.stat(r["book"]); main_ = r["k"] in CTL; c = ctl[r["tf"], CTL[r["k"]], r["dir"], r["exit"]] if main_ else np.nan; p = (np.sum(mx >= r["o"]) + 1) / (NRUN + 1) if main_ else np.nan
        rows.append(dict(tf=NAME[r["tf"]], kind=KINDS[r["k"]], dir=r["dir"], exit=r["exit"], n=s["n"], R=s["R"], e1722=s["e1722"], e2326=s["e2326"], total=s["total"], dd=s["dd"], yplus=s["yplus"], rnd=r["rnd"], few=c, p1=(np.sum(r["z"] >= r["o"]) + 1) / (NRUN + 1), p=p, ok=bool(main_ and p <= .05 and s["R"] > c and s["e1722"] > 0 and s["e2326"] > 0 and s["yplus"] >= 7)))
    d2 = pd.DataFrame(rows); d2.to_csv("tester/results/pattern-data/trapped-trade.csv", index=False); print(f"\n## 2. Торговля: {len(test)} вариантов и контроль «запертых мало», спред 0.25"); print(d2.round(3).to_string(index=False)); print("принято:", int(d2.ok.sum()))

    B, V = out[0]; print("\n## 3. Сборка без Alchemist (издержки IC Markets 0.17)"); mo = lambda b: np.bincount(b.mo - 2017 * 12 - 1, b.R, 118)
    for n, x in B.items():
        v = x["rnd"].mean(0); PC.line(n, PC.stat(x["b"]), (np.sum(v >= x["b"].R.mean()) + 1) / (NRUN + 1)); print(f"      случайные {v.mean():+.3f}; при спреде 0.25: {x['b25'].R.mean():+.3f}R, итог {x['b25'].R.sum():+.1f}; Шарп {sharpe(mo(x['b'])):.2f}")
    al = pd.concat([x["b"] for x in B.values()]).sort_values("te", kind="stable"); a25 = pd.concat([x["b25"] for x in B.values()]).sort_values("te", kind="stable"); tot = np.sum([x["rnd"].sum(0) for x in B.values()], 0); s = PC.stat(al, .25); p = (np.sum(tot >= al.R.sum()) + 1) / (NRUN + 1)
    PC.line("портфель, по 0.25 % на находку", s, p); PC.line("   то же при спреде 0.25", PC.stat(a25, .25)); m = np.array([mo(x["b"]) for x in B.values()]); u = m.sum(0); i = rng.integers(0, 118, (5000, 118)); best = int(np.argmax([sharpe(x) for x in m])); S0 = PC.stat(list(B.values())[best]["b"])
    print(f"случайный портфель: итог {tot.mean() * .25:+.1f}; Шарп портфеля {sharpe(u):.2f}, лучшей находки ({BRICKS[best]}) {sharpe(m[best]):.2f}; доля «не лучше» {np.mean(sharpe(u[i]) <= sharpe(m[best][i])):.3f}; итог / просадка {s['rdd']:.2f} против {S0['rdd']:.2f}"); print("связь по месяцам:"); print(pd.DataFrame(np.corrcoef(m), BRICKS, BRICKS).round(2).to_string())
    ok = p <= .05 and s["e1722"] > 0 and s["e2326"] > 0 and s["yplus"] >= 8 and s["rdd"] > S0["rdd"] and a25.R.sum() > 0; print("портфель принят:", bool(ok))
    print("\nсвязки с «тихим местом» H1"); q = PC.stat(B[BRICKS[0]]["b"])
    for n, b, c, p in V:
        z = PC.stat(b); PC.line(n, z, p); PC.line("   отброшенные", PC.stat(c)); print("      принято:", bool(p <= .05 and z["rdd"] > q["rdd"] and z["e1722"] >= q["e1722"] and z["e2326"] >= q["e2326"]))


if __name__ == "__main__":
    main()
