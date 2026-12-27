"""«Скрытая ликвидность»: стена (активность без хода), выход из неё, пустота — docs/prereg/2026-12-27-hidden-liquidity.md.

    pip install numba
    python3 tester/tools/hidden_liq.py --hist IC_M1_2016_2022.csv --ic IC_M1_2023_2026.csv --exness combo.pkl --m1 ictv.pkl   (собрать минутки с тиками)
    python3 tester/tools/hidden_liq.py --m1 ictv.pkl [--count | --selftest]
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
import broker_compare as BC  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_combo as PC  # noqa: E402
import screen as S  # noqa: E402
import three_locks as T  # noqa: E402
from stretch_index import stretch  # noqa: E402

TFS, NAME, Y0 = T.TFS, T.NAME, T.Y0
N, WAIT, DAYS, MEM = 6, 12, 20, 60       # свечей в месте борьбы; ждать выхода; дней для «обычного»; дней для порога
QW, MOVE = .10, .5                        # доля самых «вязких»; ход до стены в долях обычного размаха
KINDS = ("выход из стены", "выход из тихого места", "стена держит (против хода)", "пустота (по ходу)")
HZ = (1, 4, 12, 24)
NRUN, NPERM, SEED = 300, 5000, 20261231
D = None


def build(a):
    """Минутки IC Markets в UTC с числом тиков."""
    exh, _ = pd.read_pickle(a.exness); out = []
    for path, lo, hi in ((a.hist, "2016-01-01", "2023-01-01"), (a.ic, "2023-01-01", "2026-10-16")):
        d = BC.load(path); v = pd.read_csv(path, skiprows=1, header=None, usecols=(0, 5), names=["time", "tv"]); v.index = pd.to_datetime(v.time, format="%Y.%m.%d %H:%M")
        d["tv"] = v.tv[~v.index.duplicated()].reindex(d.index); h = S.resample(d[["open", "high", "low", "close"]], "1h").dropna()
        w = BC.weekly_offsets(exh[(exh.index >= h.index[0] - pd.Timedelta("7D")) & (exh.index <= h.index[-1] + pd.Timedelta("7D"))], h)
        dl = pd.Series((w["k"] - w["rule"]).to_numpy(), index=w["week"]); off = BC.rule_offset(d.index) + dl.reindex(pd.DatetimeIndex(d.index).to_period("W")).fillna(0).to_numpy()
        d = BC.to_utc(d, off); out.append(d[(d.index >= lo) & (d.index < hi)])
    pd.concat(out).to_pickle(a.m1)


@njit(cache=False)
def boxes(wall, H, L, C, bh, bl, wait):
    """Место зафиксировано на баре i (границы — последние N баров); первый выход закрытием за границу не позже wait баров."""
    out = []; i = 0; n = len(C)
    while i < n:
        if not wall[i]:
            i += 1; continue
        j = i + 1
        while j < n and j <= i + wait and bl[i] <= C[j] <= bh[i]:
            j += 1
        out.append((i, j if j < n and j <= i + wait else -1)); i = j if j > i + 1 else i + 1
    return out


def state(D, tf):
    """По закрытым свечам: активность и ход последних N свечей относительно обычных для этого времени (20 прошлых дней)."""
    m = D.m1; b = m.groupby(m.index.floor(f"{tf}min")).agg({"open": "first", "high": "max", "low": "min", "close": "last", "tv": "sum"}); ny = pd.DatetimeIndex(b.index).tz_localize("UTC").tz_convert("America/New_York")
    slot = pd.Series(ny.hour * 60 + ny.minute, index=b.index); hi, lo = b.high.rolling(N).max(), b.low.rolling(N).min(); eff, rng = b.tv.rolling(N).sum(), hi - lo
    use = lambda x: x.groupby(slot).transform(lambda v: v.shift().rolling(DAYS).median())
    E, R = eff / use(eff), rng / use(rng); q = np.log(R.clip(lower=1e-6) / E); w = MEM * 23 * 60 // tf; lowq, hiq = (q.rolling(w, min_periods=w // 2).quantile(x).shift() for x in (QW, 1 - QW)); rq = R.rolling(w, min_periods=w // 2).quantile(QW).shift()
    mv = (b.close.shift(N) - b.close.shift(2 * N)) / use(rng)
    return dict(b=b, te=(b.index + pd.Timedelta(minutes=tf)).to_numpy().astype("datetime64[ns]"), E=E, R=R, wall=((E >= 1) & (q <= lowq)).to_numpy(), quiet=((E < 1) & (R <= rq)).to_numpy(), vac=((E < 1) & (q >= hiq)).to_numpy(),
                bh=hi.to_numpy(), bl=lo.to_numpy(), mv=mv.to_numpy(), dr=np.sign(b.close - b.open.shift(N - 1)).to_numpy())


def events(D, tf, st=None):
    s = st or state(D, tf); b = s["b"]; H, L, C = (b[x].to_numpy() for x in ("high", "low", "close")); out = []; life = {}
    for k, w in ((0, s["wall"]), (1, s["quiet"])):
        z = boxes(w, H, L, C, s["bh"], s["bl"], WAIT); life[k] = np.array([(j - i) if j > 0 else np.nan for i, j in z])
        for i, j in z:
            if j > 0:
                d = 1 if C[j] > s["bh"][i] else -1; out.append((j, d, k, s["bl"][i] if d == 1 else s["bh"][i], i))
            if k == 0 and abs(s["mv"][i]) >= MOVE:
                d = -int(np.sign(s["mv"][i])); out.append((i, d, 2, s["bl"][i] if d == 1 else s["bh"][i], i))
    last = -10 ** 9
    for i in np.flatnonzero(s["vac"]):
        if i - last >= N and s["dr"][i] != 0:
            out.append((i, int(s["dr"][i]), 3, s["bl"][i] if s["dr"][i] == 1 else s["bh"][i], i)); last = i
    e = pd.DataFrame(out, columns=["bar", "d", "kind", "far", "i0"]); e["te"] = s["te"][e.bar]
    return e[e.te >= Y0].sort_values(["te", "kind"], kind="stable").reset_index(drop=True), s, life


def exits(D, e, f, atr):
    d = e.d.to_numpy(); n = len(e); b = np.maximum(d * (D.px[0][f] - e.far.to_numpy()), .5 * atr)
    return (("24 ч", np.maximum(3 * atr, P.MIN_STOP), np.full(n, np.inf)), ("за местом, 3R", np.maximum(b, P.MIN_STOP), np.full(n, 3.)))


def work(tf):
    rng = np.random.default_rng(SEED + tf); e, s, life = events(D, tf); X = D.X; te = e.te.to_numpy(); d = e.d.to_numpy(); kind = e.kind.to_numpy()
    gt = np.unique(D.m1.index[D.m1.index >= Y0].floor("15min").to_numpy()).astype("datetime64[ns]"); gw = X.fwd(gt); gc = X.at(gt)[3]; base = pd.DataFrame(gw).groupby(gc).mean(); babs = pd.DataFrame(np.abs(gw)).groupby(gc).mean()
    f, last, d1, atr, cell = D.window(te); fw = X.fwd(te); ex = d[:, None] * (fw - base.reindex(cell).to_numpy()); size = np.abs(fw) / babs.reindex(cell).to_numpy()
    t_ = pd.DatetimeIndex(te); y = t_.year.to_numpy(); mo = y * 12 + t_.month.to_numpy(); rows, M, notes = [], [], []; um = np.arange(2017 * 12 + 1, 2026 * 12 + 11)
    for k, kn in enumerate(KINDS):
        for dm in ("все", "по D1"):
            for i, h in enumerate(HZ):
                z = (kind == k) & ((d1 == d) | (dm == "все")) & np.isfinite(ex[:, i]); v = ex[z, i]; M.append(np.bincount(mo[z] - um[0], v, len(um)))
                rows.append(dict(tf=NAME[tf], kind=kn, dir=dm, h=h, n=len(v), edge=v.mean(), e1722=v[y[z] < 2023].mean(), e2326=v[y[z] >= 2023].mean()))
        z = kind == k; notes.append(f"{NAME[tf]:4s}{kn:28s} размер хода после, к обычному: " + ", ".join(f"{h} ч {np.nanmean(size[z, i]):.2f}" for i, h in enumerate(HZ)) +
                                    " | сдвиг 4 ч по годам: " + " ".join(f"{np.nanmean(ex[z & (y == q), 1]):+.2f}" for q in range(2017, 2027)))
    # меняет ли стена природу: идти за знаком последних 6 месяцев
    z = np.flatnonzero((kind == 0) & np.isfinite(ex[:, 1])); a = []
    for q in z:
        w = z[(te[z] < te[q] - np.timedelta64(1, "D")) & (te[z] >= te[q] - np.timedelta64(182, "D"))]
        if len(w) >= 20:
            a.append((mo[q], np.sign(ex[w, 1].mean()) * ex[q, 1]))
    a = np.array(a); g = pd.Series(a[:, 1]).groupby(a[:, 0]).sum(); notes.append(f"{NAME[tf]:4s}выход из стены, сторона по знаку прошлых 6 месяцев (4 ч): {a[:, 1].mean():+.3f} ATR, t {g.sum() / np.sqrt((g ** 2).sum()):+.2f}, n {len(a)}")
    for k in (0, 1):
        i0 = e.i0.to_numpy()[kind == k]; notes.append(f"{NAME[tf]:4s}{('стена', 'тихое место')[k]}: мест {len(life[k])}, вышли за {WAIT} свечей {np.isfinite(life[k]).mean():.0%}, медиана ожидания {np.nanmedian(life[k]):.0f} свечей; активность {np.median(s['E'].to_numpy()[i0]):.2f}, ход {np.median(s['R'].to_numpy()[i0]):.2f} от обычного")
    # торговля
    ok = np.flatnonzero(D.window(gt)[1] >= 0); gf, gl, _, ga, gc = D.window(gt); pool = pd.Series(ok).groupby(gc[ok]).apply(np.asarray); ii = np.array([pool[c][rng.integers(0, len(pool[c]), NRUN)] if c in pool.index else np.zeros(NRUN, int) for c in cell]); res = []
    for xn, sd, tp in exits(D, e, f, atr):
        R, XX = D.run(f, d, sd, tp, last); V = [(k, dm, T.book(e, f, R, XX, (kind == k) & ((d1 == d) | (dm == "все")))) for k in (0, 1, 2) for dm in ("все", "по D1")]
        u = np.unique(np.concatenate([b.i for *_, b in V])); pos = np.full(len(e), -1); pos[u] = np.arange(len(u)); g = ii[u].ravel()      # случайные — только для вошедших сделок
        G = D.run(gf[g], np.repeat(d[u], NRUN), np.maximum(np.repeat(sd[u] / atr[u], NRUN) * ga[g], P.MIN_STOP), np.repeat(tp[u], NRUN), gl[g])[0].reshape(-1, NRUN)
        for k, dm, b in V:
            v = np.nanmean(G[pos[b.i]], 0); res.append(dict(tf=tf, k=k, dir=dm, exit=xn, book=b, rnd=v.mean(), z=(v - v.mean()) / v.std(), o=(b.R.mean() - v.mean()) / v.std()))
    return rows, np.array(M), notes, res


def selftest(m1):
    full = {tf: events(D, tf)[0] for tf in TFS}; n = len(D.t); rng = np.random.default_rng(2); c = ["te", "d", "kind", "far"]; tot = 0; bad = 0
    for cut in rng.integers(n // 3, n, 3):
        X = D.t[cut]; q = T.Data(m1.iloc[:cut])
        for tf in TFS:
            a, b = (x[(x.te < X)][c].sort_values(c).reset_index(drop=True) for x in (full[tf], events(q, tf)[0])); tot += len(a)
            assert len(a) == len(b) and (a.te == b.te).all() and np.allclose(a.drop(columns="te").to_numpy(float), b.drop(columns="te").to_numpy(float)), (X, tf, len(a), len(b))
    print(f"selftest OK: {tot} событий совпали на обрезанных данных")


def main():
    global D
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--m1", "--hist", "--ic", "--exness")]; ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.hist:
        return build(a)
    m1 = pd.read_pickle(a.m1); assert m1.index.max() < P.CUT; D = T.Data(m1)
    if a.selftest:
        return selftest(m1)
    if a.count:
        for tf in TFS:
            e, s, life = events(D, tf); d1 = D.window(e.te.to_numpy())[2]; w, q = s["wall"], s["quiet"]
            print(NAME[tf], "свечей-стен %.1f%%, тихих %.1f%%, пустот %.1f%%" % tuple(100 * s[x].mean() for x in ("wall", "quiet", "vac")), {k: (int((e.kind == i).sum()), int(((e.kind == i) & (e.d == d1)).sum())) for i, k in enumerate(KINDS)},
                  "ход: стена %.2f, тихое %.2f; активность: %.2f, %.2f" % (s["R"][w].median(), s["R"][q].median(), s["E"][w].median(), s["E"][q].median()), "по годам", e[e.kind == 0].groupby(pd.DatetimeIndex(e[e.kind == 0].te).year).size().tolist())
        return
    with Pool(4) as p:
        out = dict(zip((5, 15, 30, 60), p.map(work, (5, 15, 30, 60), chunksize=1)))
    rng = np.random.default_rng(SEED); df = pd.DataFrame([r for tf in TFS for r in out[tf][0]]); M = np.concatenate([out[tf][1] for tf in TFS]); sd = np.sqrt((M ** 2).sum(1)); t = M.sum(1) / sd
    mx = np.abs(rng.choice([-1, 1], (NPERM, M.shape[1])) @ M.T / sd).max(1); df["t"] = t; df["p"] = [(np.sum(mx >= abs(x)) + 1) / (NPERM + 1) for x in t]; df.to_csv("tester/results/pattern-data/hidden-liq-map.csv", index=False)
    pd.set_option("display.width", 220); print(f"## 1. Карта: {len(df)} тестов, порог |t| {np.quantile(mx, .95):.2f}; сдвиг в ATR H1 сверх обычного, издержки ≈ {.25 / np.nanmedian(D.X.atr):.3f}")
    print(df.pivot_table(index=["tf", "kind", "dir"], columns="h", values=["edge", "t"], sort=False).round(3).to_string()); print("лучшие по |t|:"); print(df.reindex(df.t.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False)); print()
    for tf in TFS:
        print("\n".join(out[tf][2]))
    res = [r for tf in TFS for r in out[tf][3]]; test = [r for r in res if r["k"] != 1]; mx = np.max([r["z"] for r in test], 0); ctl = {(r["tf"], r["dir"], r["exit"]): r["book"].R.mean() for r in res if r["k"] == 1}; rows = []
    for r in res:
        s = PC.stat(r["book"]); p = (np.sum(mx >= r["o"]) + 1) / (NRUN + 1); c = ctl[r["tf"], r["dir"], r["exit"]]
        rows.append(dict(tf=NAME[r["tf"]], kind=KINDS[r["k"]], dir=r["dir"], exit=r["exit"], n=s["n"], R=s["R"], e1722=s["e1722"], e2326=s["e2326"], total=s["total"], dd=s["dd"], yplus=s["yplus"], rnd=r["rnd"], quiet=c, p1=(np.sum(r["z"] >= r["o"]) + 1) / (NRUN + 1), p=p if r["k"] != 1 else np.nan,
                         ok=r["k"] != 1 and p <= .05 and s["R"] > c and s["e1722"] > 0 and s["e2326"] > 0 and s["yplus"] >= 7))
    d2 = pd.DataFrame(rows); d2.to_csv("tester/results/pattern-data/hidden-liq-trade.csv", index=False); print(f"\n## 2. Торговля: {len(test)} вариантов и контроль «тихое место», спред 0.25"); print(d2.round(3).to_string(index=False)); print("принято:", int(d2.ok.sum()))

    print("\n## 3. Вместе с Alchemist (H1)"); X, F = D.X, D.X.F; up, dn = S.h4_filter(D.h1, F); al = np.array([i for i, s in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s == 1 and X.d1[i - 1] == 1]); al = al[D.Ft[al] >= Y0]
    at = D.Ft[al]; f, last, _, atr, _ = D.window(at); one = np.ones(len(al), int); R, XX = D.run(f, one, np.maximum(3 * atr, 1.), np.full(len(al), np.inf), last); ea = pd.DataFrame(dict(te=at, d=one)); bk = lambda m: T.book(ea, f, R, XX, m)
    A = bk(np.ones(len(al), bool)); PC.line("Alchemist", PC.stat(A)); ir = stretch(F)[1][al - 1] < .75; PC.line("Alchemist + растянутость", PC.stat(bk(ir)))
    e, s, _ = events(D, 60); wt = s["te"][s["wall"]]; j = np.searchsorted(wt, at, side="right") - 1; near = (j >= 0) & (np.searchsorted(D.Ft, at) - np.searchsorted(D.Ft, wt[np.maximum(j, 0)]) < N)
    g = e[(e.kind == 0) & (e.d == 1)].te.to_numpy(); j = np.searchsorted(g, at, side="right") - 1; conf = (j >= 0) & (np.searchsorted(D.Ft, at) - np.searchsorted(D.Ft, g[np.maximum(j, 0)]) <= 24)
    c, tv = D.px[3], D.m1.tv.to_numpy(); emp = np.zeros(len(al), bool)
    for q, (b, a_, t0) in enumerate(zip(f, atr, at)):                  # пустота над ценой: тиков за 20 торговых дней в полосе 1 ATR сверху меньше, чем снизу
        i = np.searchsorted(D.t, t0 - np.timedelta64(28, "D")); x = c[i:b]; w = tv[i:b]; p0 = c[b - 1]; emp[q] = w[(x > p0) & (x <= p0 + a_)].sum() < w[(x <= p0) & (x > p0 - a_)].sum()
    V = [("запрет: рост упёрся в стену (последние 6 ч)", ~near), ("подтверждение: выход из стены вверх за 24 ч", conf), ("наверху пустее, чем внизу", emp)]; Q, o = [], []
    for _, k in V:
        r = bk(k).R.mean(); z = np.array([bk(rng.permutation(k)).R.mean() for _ in range(1000)]); Q.append((z - z.mean()) / z.std()); o.append((r - z.mean()) / z.std())
    mx = np.max(Q, 0)
    for (n, k), v in zip(V, o):
        PC.line(n, PC.stat(bk(k)), (np.sum(mx >= v) + 1) / 1001); PC.line("   отброшенные", PC.stat(bk(~k))); PC.line("   то же + растянутость", PC.stat(bk(k & ir)))
    B = next(r["book"] for r in res if (r["tf"], r["k"], r["dir"], r["exit"]) == (60, 0, "по D1", "24 ч")); PC.line("два бота по 0.5 %: + выход из стены H1 по D1", PC.stat(pd.concat([A, B]).sort_values("te"), .5))
    um = np.arange(2017 * 12 + 1, 2026 * 12 + 11); u, v = (np.bincount(b.mo - um[0], b.R, len(um)) for b in (A, B)); sh = lambda x: x.mean(-1) / x.std(-1) * np.sqrt(12); i = rng.integers(0, len(um), (5000, len(um)))
    print(f"Шарп: Alchemist {sh(u):.2f}, вместе {sh(u + v):.2f}; доля «не лучше» {np.mean(sh((u + v)[i]) <= sh(u[i])):.3f}; связь по месяцам {np.corrcoef(u, v)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
