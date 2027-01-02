"""«Куда тоньше, туда и легче»: перекос заявок в стакане и ход цены — docs/prereg/2027-01-02-thin-side.md.

    python3 tester/tools/thin_side.py --m1 bars_XAUUSDm_M1.csv --dir папка_с_ГГГГ-ММ-ДД.zip [--count | --selftest]

Цены и сделки — Exness, стакан — фьючерс Binance XAUUSDT (bookDepth, снимок раз в 30 секунд; до 30.09.2026, октябрь не читаем: холдаут).
"""
import argparse
import glob
import os
import sys
import zipfile

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import wall_side as W  # noqa: E402  (ставит P.SWAP = 0: своп считается отдельно)
import hidden_liq as HL  # noqa: E402
import three_locks as T  # noqa: E402
import turn_entry as TE  # noqa: E402

TFS, NAME, HZ = (60, 5, 15, 30), T.NAME, (1, 4, 12, 24)
A0, A1, END = np.datetime64("2026-02-01"), np.datetime64("2026-10-01"), pd.Timestamp("2026-10-01")
QP, DAYS, DMIN, MEM, MMIN, BACK_H, MINSNAP, STUCK = .80, 20, 10, 20, 10, 4, .5, .1
BROKEN = (pd.Timestamp("2026-09-03"), pd.Timestamp("2026-09-12"))      # запись биржи сломана: зависшая заявка в 1 700 USD вместо 5 млн
PLACES, SIDES, EXITS = ("тихое место", "край 4 часов"), ("в тонкую", "в толстую"), W.EXITS
NRUN, SEED = 1000, 20270103


def depth(folder):
    """Минутные суммы ln(заявок) снизу и сверху в 0.2 % и 1 % от цены и число снимков; сломанные снимки выброшены."""
    cache = os.path.join(folder, "depth-minute.pkl")
    if os.path.exists(cache):
        m = pd.read_pickle(cache)
    else:
        out = []
        for p in sorted(glob.glob(os.path.join(folder, "20*.zip"))):
            if pd.Timestamp(os.path.basename(p)[:10]) >= END:
                continue
            z = zipfile.ZipFile(p); x = pd.read_csv(z.open(z.namelist()[0])); x = x[x.percentage.abs().isin([.2, 1.]) & (x.notional > 0)]; x["t"] = pd.to_datetime(x.timestamp); out.append(x.pivot_table(index="t", columns="percentage", values="notional"))
        m = pd.concat(out).sort_index().rename(columns={-.2: "b02", .2: "a02", -1.: "b1", 1.: "a1"}).dropna(); m = m[~m.index.duplicated()]; m = m[(m.index < BROKEN[0]) | (m.index >= BROKEN[1])]
        u = m.resample("1D").median().shift().rolling(DAYS, min_periods=3).median().reindex(m.index, method="ffill"); m = np.log(m[~(m < STUCK * u).any(axis=1)]); g = m.groupby(m.index.floor("min")); m = g.sum().join(g.count().add_prefix("n_")); m.to_pickle(cache)
    assert m.index.max() < END, "в стакане есть холдаут"; return m


def skew(m1, dp, step, win, lv="02"):
    """На сетке step минут — перекос за последние win минут: x = (низ к своему обычному) − (верх к своему обычному), в логарифмах. Только прошлое."""
    b0 = pd.DatetimeIndex(np.unique(m1.index[m1.index >= "2026-01-01"].floor(f"{step}min"))); cal = pd.date_range(b0[0].normalize(), b0[-1], freq=f"{step}min"); n = win // step
    g = dp.groupby(dp.index.floor(f"{step}min")).sum().reindex(cal).fillna(0.); ny = b0.tz_localize("UTC").tz_convert("America/New_York"); slot = pd.Series(ny.hour * 60 + ny.minute, index=b0); dev = {}
    for s in "ba":
        cs = lambda c: np.r_[0., np.cumsum(g[c].to_numpy())]; df = lambda c: (lambda z: np.r_[np.full(n - 1, np.nan), z[n:] - z[:-n]])(cs(c)); k = df(f"n_{s}{lv}"); v = pd.Series(np.where(k >= 2 * win * MINSNAP, df(f"{s}{lv}") / np.maximum(k, 1), np.nan), index=cal).reindex(b0)
        dev[s] = v - v.groupby(slot).transform(lambda z: z.shift().rolling(DAYS, min_periods=DMIN).median())
    x = dev["b"] - dev["a"]; day = 23 * 60 // step; thr = x.abs().rolling(MEM * day, min_periods=MMIN * day).quantile(QP).shift(); hot = x.abs() >= thr
    side = np.where(hot & (x > 0) & (dev["a"] < 0), 1, np.where(hot & (x < 0) & (dev["b"] < 0), -1, 0))
    return pd.DataFrame(dict(te=b0 + pd.Timedelta(minutes=step), x=x.to_numpy(), thr=thr.to_numpy(), a=dev["a"].to_numpy(), b=dev["b"].to_numpy(), side=side), index=b0)


def places(D, tf):
    """Выходы без стакана: 0 — из «тихого места» (как C7), 1 — первое закрытие за максимумом или минимумом прошлых 4 часов."""
    e = HL.events(D, tf)[0]; q = e[e.kind == 1]; out = [pd.DataFrame(dict(te=q.te.to_numpy(), d=q.d.to_numpy(), place=0))]
    m = D.m1[D.m1.index >= "2025-12-01"]; b = m.groupby(m.index.floor(f"{tf}min")).agg({"high": "max", "low": "min", "close": "last"}); n = BACK_H * 60 // tf
    whole = (b.index - pd.Series(b.index, index=b.index).shift(n)) == pd.Timedelta(hours=BACK_H); up, dn = b.close > b.high.rolling(n).max().shift(), b.close < b.low.rolling(n).min().shift(); d = np.where(up, 1, np.where(dn, -1, 0)); first = d != np.r_[0, d[:-1]]; k = np.flatnonzero((d != 0) & first & whole.to_numpy())
    out.append(pd.DataFrame(dict(te=(b.index[k] + pd.Timedelta(minutes=tf)).to_numpy(), d=d[k], place=1))); e = pd.concat(out); e["te"] = e.te.astype("datetime64[ns]"); return e[(e.te >= A0) & (e.te < A1)].sort_values(["te", "place"], kind="stable").reset_index(drop=True)


def events(D, m1, dp, tf, sk=None):
    """Выходы и перекос за час ДО свечи выхода: сама свеча двигает стакан, её не берём."""
    s = (skew(m1, dp, 5, 60) if sk is None else sk).set_index("te"); e = places(D, tf); e["x"] = s.x.reindex(pd.DatetimeIndex(e.te) - pd.Timedelta(minutes=tf)).to_numpy(); e = e[e.x.notna()]; e["side"] = (e.x * e.d <= 0).astype(int); return e.reset_index(drop=True)


def cells(t):
    t = pd.DatetimeIndex(t); return t.month.to_numpy() * 100 + t.hour.to_numpy()


def stat(b):
    eq = np.r_[0, b.R.cumsum()]; m = pd.DatetimeIndex(b.te).month
    return dict(n=len(b), R=b.R.mean(), sd=b.R.std(), total=eq[-1], dd=(np.maximum.accumulate(eq) - eq).max(), h1=b.R[m <= 5].mean(), h2=b.R[m > 5].mean(), mon=int((b.R.groupby(m).sum() > 0).sum()), buy=b.R[b.d == 1].sum(), sell=b.R[b.d == -1].sum())


def clean(D, te, fw):
    """Ход вперёд за вычетом обычного для месяца и часа и того, что объясняет уже пройденный ход за 1, 4 и 24 часа."""
    c, t = D.px[3], D.t; at = lambda q: c[np.maximum(np.searchsorted(t, q) - 1, 0)]; atr = D.X.at(te)[2]; P0 = np.column_stack([(at(te) - at(te - np.timedelta64(h, "h"))) / atr for h in (1, 4, 24)]); dm = lambda v: v - pd.DataFrame(v).groupby(cells(te)).transform("mean").to_numpy(); out = np.full(fw.shape, np.nan)
    for i in range(fw.shape[1]):
        ok = np.isfinite(fw[:, i]) & np.isfinite(P0).all(1); z = dm(np.where(ok[:, None], np.column_stack([fw[:, i], P0]), np.nan))[ok]; out[ok, i] = z[:, 0] - z[:, 1:] @ np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)[0]
    return out


def chart(D, m1, dp, lv):
    """Карта: ход в тонкую сторону сверх обычного (см. clean); сравнение — тот же перекос, сдвинутый на целые дни по кругу."""
    res, sh = [], []
    for tf in TFS:
        s = skew(m1, dp, tf, tf, lv); s = s[s.thr.notna() & s.x.notna() & (s.te >= pd.Timestamp(A0)) & (s.te < END)]; te = s.te.to_numpy().astype("datetime64[ns]"); raw = D.X.fwd(te); ex = clean(D, te, raw); ti = pd.DatetimeIndex(te); di, du = pd.factorize(ti.normalize(), sort=True); sl = (ti.hour * 60 + ti.minute).to_numpy() // tf; nd = len(du); S = np.zeros((nd, 1440 // tf)); S[di, sl] = s.side; raw = raw - pd.DataFrame(raw).groupby(cells(te)).transform("mean").to_numpy()
        for i, h in enumerate(HZ):
            F = np.full(S.shape, np.nan); F[di, sl] = ex[:, i]; ok = np.isfinite(F); F0 = np.where(ok, F, 0.)
            def mean(k): r = np.roll(S, k, 0); return (r * F0).sum() / max(1, ((r != 0) & ok).sum())
            null = np.array([mean(k) for k in range(5, nd - 4)]); o = mean(0); mo = du.month.to_numpy(); g = (S * F0).sum(1); res.append(dict(depth=lv, tf=NAME[tf], h=h, n=int(((S != 0) & ok).sum()), edge=o, raw=np.nanmean((raw[:, i] * s.side.to_numpy())[s.side != 0]), h1=(S * F0)[mo <= 5].sum() / max(1, ((S != 0) & ok)[mo <= 5].sum()), h2=(S * F0)[mo > 5].sum() / max(1, ((S != 0) & ok)[mo > 5].sum()), mon=int((pd.Series(g).groupby(mo).sum() > 0).sum()), z=(o - null.mean()) / null.std(), p1=(np.sum(null >= o) + 1) / (len(null) + 1))); sh.append((nd, (null - null.mean()) / null.std()))
    n = min(len(z) for _, z in sh); mx = np.max([z[:n] for _, z in sh], 0)
    for r in res:
        r["p"] = (np.sum(mx >= r["z"]) + 1) / (n + 1); r["ok"] = bool(r["p"] <= .05 and r["h1"] > 0 and r["h2"] > 0 and r["mon"] >= 5)
    return pd.DataFrame(res)


def selftest(D, m1, dp):
    tot = 0; full = {tf: events(D, m1, dp, tf) for tf in TFS}
    for X in pd.to_datetime(["2026-03-11 11:00", "2026-05-06 15:30", "2026-07-16 08:15", "2026-09-22 13:05"]):
        D2 = T.Data(m1[m1.index < X])
        for tf in TFS:
            a, b = full[tf], events(D2, m1[m1.index < X], dp[dp.index < X], tf); a, b = (x[x.te < np.datetime64(X)].reset_index(drop=True) for x in (a, b)); tot += len(a); pd.testing.assert_frame_equal(a, b)
    s = skew(m1, dp, 60, 60); ny = s.index.tz_localize("UTC").tz_convert("America/New_York").hour; q = np.flatnonzero((s.side != 0) & (s.te >= pd.Timestamp(A0)))[::23]; hr = lambda t, c: (lambda w: w[c].sum() / w["n_" + c].sum() if w["n_" + c].sum() >= 60 else np.nan)(dp.loc[t:t + pd.Timedelta("59min")])
    for i in q:                                                      # простая запись правила на H1
        dv = {}
        for c in ("b02", "a02"):
            past = s.index[:i][ny[:i] == ny[i]][-DAYS:]; dv[c] = hr(s.index[i], c) - np.nanmedian([hr(t, c) for t in past])
        x = dv["b02"] - dv["a02"]; assert np.isclose(x, s.x.iloc[i]) and abs(x) >= s.thr.iloc[i] and s.side.iloc[i] == np.sign(x) and (dv["a02"] if x > 0 else dv["b02"]) < 0
    hx = s.set_index("te").x; w = full[60]; eq = lambda sh: np.mean(np.isclose(hx.reindex(pd.DatetimeIndex(w.te) - sh), w.x)); assert eq(pd.Timedelta("1h")) > .95 and eq(pd.Timedelta(0)) < .05      # перекос — до свечи выхода; остальное — дни с ранним закрытием
    e = full[60]; e = e[e.place == 1]; H1 = D.h1
    for r in e.iloc[::11].itertuples():
        t = pd.Timestamp(r.te); w = H1[(H1.index >= t - pd.Timedelta("5h")) & (H1.index < t - pd.Timedelta("1h"))]; c = H1.close[t - pd.Timedelta("1h")]; assert len(w) == 4 and (c > w.high.max() if r.d == 1 else c < w.low.min())
    print(f"selftest OK: {tot} событий совпали на обрезанных данных, {len(q)} перекосов и {len(e.iloc[::11])} выходов — с простой записью правила")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out", default="tester/results/pattern-data/thin-side.csv"); a = ap.parse_args()
    m1 = pd.read_csv(a.m1); m1.index = pd.to_datetime(m1.time, format="%Y.%m.%d %H:%M"); m1 = m1.rename(columns=dict(tick_volume="tv")); m1 = m1[~m1.index.duplicated()].sort_index()[["open", "high", "low", "close", "tv"]]; m1 = m1[(m1.index >= "2025-06-01") & (m1.index < "2026-10-15")]; dp = depth(a.dir); D = T.Data(m1)
    if a.selftest:
        return selftest(D, m1, dp)
    sk = skew(m1, dp, 5, 60)
    if a.count:
        for tf in TFS:
            s = skew(m1, dp, tf, tf); s = s[s.thr.notna() & s.x.notna() & (s.te >= pd.Timestamp(A0))]; e = events(D, m1, dp, tf, sk); f, last, _ = W.half(D, e.te.to_numpy(), 24)
            print(NAME[tf], "свечей", len(s), "с", str(s.te.min())[:10], f"перекос вверх {np.mean(s.side == 1):.0%}, вниз {np.mean(s.side == -1):.0%}, порог {np.exp(s.thr.median()):.2f} раза, наибольший {np.exp(s.x.abs().max()):.1f} | выходы с", str(e.te.min())[:10], {p: {q: int(((e.place == i) & (e.side == j) & (last >= 0)).sum()) for j, q in enumerate(SIDES)} for i, p in enumerate(PLACES)})
        return
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); M = pd.concat([chart(D, m1, dp, "02"), chart(D, m1, dp, "1")]); M.to_csv(a.out.replace(".csv", "-map.csv"), index=False); print("## Карта: ход в тонкую сторону сверх обычного, ATR H1 (02 — главная, 1 — справочно)"); print(M.round(3).to_string(index=False))
    rng = np.random.default_rng(SEED); gt = np.unique(m1.index[(m1.index >= A0) & (m1.index < A1)].floor("15min").to_numpy()).astype("datetime64[ns]"); gok = np.flatnonzero(D.window(gt)[1] >= 0); gc = cells(gt); pool = {k: gok[gc[gok] == k] for k in np.unique(gc)}; rows = []
    for tf in TFS:
        e = events(D, m1, dp, tf, sk); te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); cc = cells(te); pick = np.array([rng.choice(pool[k], NRUN) if len(pool.get(k, ())) else np.full(NRUN, -1) for k in cc])
        for x, xn in enumerate(EXITS):
            h = (24, 4)[x]; f, last, atr = W.half(D, te, h); R, X = W.trade(D, f, last, atr, d, x); Ro, _ = W.trade(D, f, last, atr, d, x, swap=W.OLD); Rh, _ = W.trade(D, f, last, atr, d, x, spr=.35, slip=.10); gf, gl, ga = W.half(D, gt, h)
            for p in range(2):
                for k in range(2):
                    lk = np.where((e.place == p) & (e.side == k), last, -1); b = TE.book(te, d, R, TE.pick(f, R, X, lk)); i = b.i.to_numpy(); qq = pick[i].ravel(); r = np.nanmean(W.trade(D, gf[qq], np.where(qq >= 0, gl[qq], -1), ga[qq], np.repeat(d[i], NRUN), x)[0].reshape(len(i), NRUN), 0)
                    rows.append(dict(tf=NAME[tf], place=PLACES[p], side=SIDES[k], exit=xn, **stat(b), old_swap=np.nanmean(Ro[i]), hard=np.nanmean(Rh[i]), rnd=r.mean(), se=r.std(), z=(r - r.mean()) / r.std(), o=(b.R.mean() - r.mean()) / r.std()))
    mx = np.max([r["z"] for r in rows if r["side"] == SIDES[0]], 0); other = {(r["tf"], r["place"], r["exit"], r["side"]): r["R"] for r in rows}
    for r in rows:
        t = r["side"] == SIDES[0]; z, o = r.pop("z"), r.pop("o"); r["p1"] = (np.sum(z >= o) + 1) / (NRUN + 1); r["p"] = (np.sum(mx >= o) + 1) / (NRUN + 1) if t else np.nan; c = [other[r["tf"], r["place"], r["exit"], s] for s in SIDES[1:]]
        r["ok"] = bool(t and r["p"] <= .05 and r["n"] >= 40 and r["h1"] > 0 and r["h2"] > 0 and r["mon"] >= 5 and r["R"] > max(c) and r["hard"] > 0)
    q = pd.DataFrame(rows); q.to_csv(a.out, index=False); print("\n## Торговля: 16 вариантов «в тонкую» и контроли"); print(q.round(3).to_string(index=False)); print("принято: карта", int(M[M.depth == "02"].ok.sum()), "из 16, торговля", int(q.ok.sum()), "из 16")


if __name__ == "__main__":
    main()
