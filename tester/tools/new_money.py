"""«Новые деньги или закрытие»: открытый интерес при выходе цены за границу — docs/prereg/2027-01-02-new-money.md.

    python3 tester/tools/new_money.py --m1 bars_XAUUSDm_M1.csv --dir папка_с_ГГГГ-ММ-ДД.zip [--count | --selftest]

Цены и сделки — Exness, открытый интерес — фьючерс Binance XAUUSDT (metrics, раз в 5 минут; до 30.09.2026, октябрь не читаем: холдаут).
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
import thin_side as H  # noqa: E402
import wall_side as W  # noqa: E402
import three_locks as T  # noqa: E402
import turn_entry as TE  # noqa: E402

TFS, NAME, HZ, A0, A1, END, PLACES, EXITS = H.TFS, H.NAME, H.HZ, H.A0, H.A1, H.END, H.PLACES, H.EXITS
SIDES = ("новые деньги", "закрытие"); QO, QM, MEM, MMIN, WMIN, STALE = .80, .50, 20, 10, 15, 10     # порог изменения интереса и хода, дней памяти, минимум дней, окно не меньше, мин; старость значения, мин
NRUN, SEED = 1000, 20270104


def interest(folder):
    """ln открытого интереса (унции) на метку времени; метка T — состояние на конец пятиминутки, кончившейся в T."""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "20*.zip"))):
        if pd.Timestamp(os.path.basename(p)[:10]) < END:
            z = zipfile.ZipFile(p); out.append(pd.read_csv(z.open(z.namelist()[0]))[["create_time", "sum_open_interest"]])
    x = pd.concat(out); s = pd.Series(x.sum_open_interest.to_numpy(float), index=pd.to_datetime(x.create_time)).sort_index(); s = s[~s.index.duplicated() & (s > 0)]; s = s[s.index < END]; return np.log(s)


def grow(oi, te, w):
    """Изменение ln интереса за w минут до момента te — по последним значениям не старше STALE минут."""
    t = oi.index.to_numpy().astype("datetime64[ns]"); v = oi.to_numpy(); te = np.asarray(te).astype("datetime64[ns]")
    def at(q): i = np.searchsorted(t, q, side="right") - 1; return np.where((i >= 0) & (q - t[np.maximum(i, 0)] <= np.timedelta64(STALE, "m")), v[np.maximum(i, 0)], np.nan)
    return at(te) - at(te - np.timedelta64(w, "m"))


def win(tf):
    return max(tf, WMIN)


def bars(D, m1, oi, tf):
    """Закрытые свечи: знак хода цены за окно и знак сильного изменения интереса; пороги — 20 прошлых дней."""
    b = pd.DatetimeIndex(np.unique(m1.index[m1.index >= "2026-01-10"].floor(f"{tf}min"))); te = (b + pd.Timedelta(minutes=tf)).to_numpy().astype("datetime64[ns]"); w = win(tf); c, t = D.px[3], D.t; at = lambda q: c[np.maximum(np.searchsorted(t, q) - 1, 0)]
    s = pd.DataFrame(dict(x=grow(oi, te, w), mv=at(te) - at(te - np.timedelta64(w, "m")))); day = 23 * 60 // tf; q = lambda v, z: v.abs().rolling(MEM * day, min_periods=MMIN * day).quantile(z).shift(); tx, tm = q(s.x, QO), q(s.mv, QM)
    s["te"] = te; s["known"] = s.x.notna() & tx.notna() & tm.notna(); s["o"] = np.where(s.known & (s.x.abs() >= tx), np.sign(s.x), 0.); s["d"] = np.where(s.known & (s.mv.abs() >= tm), np.sign(s.mv), 0.); return s


def events(D, oi, tf):
    """Те же выходы, что в thin_side.places; сторона — растёт или падает интерес к закрытию свечи выхода."""
    e = H.places(D, tf); e["x"] = grow(oi, e.te, win(tf)); e = e[e.x.notna() & (e.x != 0)]; e["side"] = (e.x < 0).astype(int); return e.reset_index(drop=True)


def chart(D, m1, oi):
    """Карта: ход дальше по движению при росте интереса и против — при падении, сверх обычного (H.clean). Сравнение — интерес, сдвинутый на целые дни по кругу."""
    res, sh = [], []
    for tf in TFS:
        s = bars(D, m1, oi, tf); s = s[s.known & (s.te >= A0) & (s.te < A1)]; te = s.te.to_numpy().astype("datetime64[ns]"); ex = H.clean(D, te, D.X.fwd(te)); ti = pd.DatetimeIndex(te); di, du = pd.factorize(ti.normalize(), sort=True); sl = (ti.hour * 60 + ti.minute).to_numpy() // tf; nd = len(du); O, M = (np.zeros((nd, 1440 // tf)) for _ in range(2)); O[di, sl], M[di, sl] = s.o, s.d; mo = du.month.to_numpy()
        for i, h in enumerate(HZ):
            F = np.full(O.shape, np.nan); F[di, sl] = ex[:, i]; ok = np.isfinite(F); G = np.where(ok, F, 0.) * M; use = ok & (M != 0)
            def mean(k, z=slice(None)): r = np.roll(O, k, 0); return (r * G)[z].sum() / max(1, ((r != 0) & use)[z].sum())
            null = np.array([mean(k) for k in range(5, nd - 4)]); o = mean(0); res.append(dict(tf=NAME[tf], h=h, n_new=int(((O > 0) & use).sum()), n_close=int(((O < 0) & use).sum()), new=G[(O > 0) & use].mean(), close=G[(O < 0) & use].mean(), edge=o, h1=mean(0, mo <= 5), h2=mean(0, mo > 5), mon=int((pd.Series((O * G).sum(1)).groupby(mo).sum() > 0).sum()), z=(o - null.mean()) / null.std(), p1=(np.sum(null >= o) + 1) / (len(null) + 1))); sh.append((null - null.mean()) / null.std())
    n = min(map(len, sh)); mx = np.max([z[:n] for z in sh], 0)
    for r in res:
        r["p"] = (np.sum(mx >= r["z"]) + 1) / (n + 1); r["ok"] = bool(r["p"] <= .05 and r["h1"] > 0 and r["h2"] > 0 and r["mon"] >= 5)
    return pd.DataFrame(res)


def shifted(oi, e, tf, R, ok, days):
    """Разница «новые деньги − закрытие» на всех сигналах и p против интереса, взятого из других дней в тот же час."""
    te = pd.DatetimeIndex(e.te); k0 = days.get_indexer(te.normalize()); tod = te - te.normalize(); ok = ok & (k0 >= 0)
    def diff(k): x = e.x.to_numpy() if k == 0 else grow(oi, (days[(k0 + k) % len(days)] + tod).to_numpy(), win(tf)); return R[ok & (x > 0)].mean() - R[ok & (x < 0)].mean()
    o = diff(0); n = np.array([diff(k) for k in range(5, len(days) - 4)]); return o, (np.sum(n >= o) + 1) / (len(n) + 1)


def selftest(D, m1, oi):
    tot = 0; full = {tf: (events(D, oi, tf), bars(D, m1, oi, tf)) for tf in TFS}
    for X in pd.to_datetime(["2026-03-11 11:00", "2026-05-06 15:30", "2026-07-16 08:15", "2026-09-22 13:05"]):
        D2 = T.Data(m1[m1.index < X]); o2 = oi[oi.index < X]
        for tf in TFS:
            for a, b in zip(full[tf], (events(D2, o2, tf), bars(D2, m1[m1.index < X], o2, tf))):
                a, b = (x[x.te < np.datetime64(X)].reset_index(drop=True) for x in (a, b)); tot += len(a); pd.testing.assert_frame_equal(a, b)
    n = 0
    for tf in TFS:                                                   # простая запись правила
        for r in full[tf][0].iloc[::101].itertuples():
            a, b = (oi[:pd.Timestamp(r.te) - pd.Timedelta(minutes=q)].iloc[-1] for q in (0, max(tf, 15))); assert np.isclose(a - b, r.x) and r.side == int(a < b); n += 1
    print(f"selftest OK: {tot} строк совпали на обрезанных данных, {n} выходов — с простой записью правила")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out", default="tester/results/pattern-data/new-money.csv"); a = ap.parse_args()
    m1 = pd.read_csv(a.m1); m1.index = pd.to_datetime(m1.time, format="%Y.%m.%d %H:%M"); m1 = m1.rename(columns=dict(tick_volume="tv")); m1 = m1[~m1.index.duplicated()].sort_index()[["open", "high", "low", "close", "tv"]]; m1 = m1[(m1.index >= "2025-06-01") & (m1.index < "2026-10-15")]; oi = interest(a.dir); D = T.Data(m1)
    if a.selftest:
        return selftest(D, m1, oi)
    if a.count:
        for tf in TFS:
            e = events(D, oi, tf); f, last, _ = W.half(D, e.te.to_numpy(), 24); s = bars(D, m1, oi, tf); s = s[s.known & (s.te >= A0) & (s.te < A1)]; z = s.o * s.d
            print(NAME[tf], "свечей", len(s), f"ход + рост {int(((s.o > 0) & (s.d != 0)).sum())}, ход + падение {int(((s.o < 0) & (s.d != 0)).sum())} | выходы:", {p: {q: int(((e.place == i) & (e.side == j) & (last >= 0)).sum()) for j, q in enumerate(SIDES)} for i, p in enumerate(PLACES)}, "медиана |изменения|", f"{e.x.abs().median():.2%}")
        return
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); M = chart(D, m1, oi); M.to_csv(a.out.replace(".csv", "-map.csv"), index=False); print("## Карта, ATR H1: new, close — ход дальше по движению; edge — разница природы"); print(M.round(3).to_string(index=False))
    rng = np.random.default_rng(SEED); inw = m1.index[(m1.index >= A0) & (m1.index < A1)]; days = inw.normalize().unique(); gt = np.unique(inw.floor("15min").to_numpy()).astype("datetime64[ns]"); gok = np.flatnonzero(D.window(gt)[1] >= 0); gc = H.cells(gt); pool = {k: gok[gc[gok] == k] for k in np.unique(gc)}; rows = []
    for tf in TFS:
        e = events(D, oi, tf); te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); pick = np.array([rng.choice(pool[k], NRUN) if len(pool.get(k, ())) else np.full(NRUN, -1) for k in H.cells(te)])
        for x, xn in enumerate(EXITS):
            h = (24, 4)[x]; f, last, atr = W.half(D, te, h); R, X = W.trade(D, f, last, atr, d, x); Ro, _ = W.trade(D, f, last, atr, d, x, swap=W.OLD); Rh, _ = W.trade(D, f, last, atr, d, x, spr=.35, slip=.10); gf, gl, ga = W.half(D, gt, h)
            for p in range(2):
                dif, pd_ = shifted(oi, e, tf, R, (e.place == p).to_numpy() & (last >= 0) & np.isfinite(R), days)
                for k in range(2):
                    lk = np.where((e.place == p) & (e.side == k), last, -1); b = TE.book(te, d, R, TE.pick(f, R, X, lk)); i = b.i.to_numpy(); qq = pick[i].ravel(); r = np.nanmean(W.trade(D, gf[qq], np.where(qq >= 0, gl[qq], -1), ga[qq], np.repeat(d[i], NRUN), x)[0].reshape(len(i), NRUN), 0)
                    rows.append(dict(tf=NAME[tf], place=PLACES[p], side=SIDES[k], exit=xn, **H.stat(b), old_swap=np.nanmean(Ro[i]), hard=np.nanmean(Rh[i]), no2=np.sort(b.R)[:-2].mean(), diff=dif, pdiff=pd_, rnd=r.mean(), se=r.std(), z=(r - r.mean()) / r.std(), o=(b.R.mean() - r.mean()) / r.std()))
    mx = np.max([r["z"] for r in rows if r["side"] == SIDES[0]], 0)
    for r in rows:
        t = r["side"] == SIDES[0]; z, o = r.pop("z"), r.pop("o"); r["p1"] = (np.sum(z >= o) + 1) / (NRUN + 1); r["p"] = (np.sum(mx >= o) + 1) / (NRUN + 1) if t else np.nan
        r["ok"] = bool(t and r["p"] <= .05 and r["pdiff"] <= .05 and r["diff"] > 0 and r["n"] >= 40 and r["h1"] > 0 and r["h2"] > 0 and r["mon"] >= 5 and r["hard"] > 0 and r["no2"] > 0)
    q = pd.DataFrame(rows); q.to_csv(a.out, index=False); print("\n## Торговля: 16 вариантов «новые деньги» и контроль «закрытие»"); print(q.round(3).to_string(index=False)); print("принято: карта", int(M.ok.sum()), "из 16, торговля", int(q.ok.sum()), "из 16")


if __name__ == "__main__":
    main()
