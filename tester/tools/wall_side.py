"""«Кто упёрся в стену»: час с перевесом одной стороны, а цена стоит — docs/prereg/2026-12-29-wall-side.md.

    python3 tester/tools/wall_side.py --m1 bars_XAUUSDm_M1.csv --dir папка_с_XAUUSDT-1m-ГГГГ-ММ.zip [--count | --selftest]

Цены и сделки — Exness, объём по сторонам — фьючерс Binance XAUUSDT (декабрь 2025 — сентябрь 2026; октябрь не читаем: холдаут).
"""
import argparse
import os
import sys

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import binance_gold_check as BG  # noqa: E402
import param_sweep as P  # noqa: E402

P.SWAP = 0.                               # своп считаем отдельно: до первого вызова движка, иначе он запомнит старую ставку
import early_exit as E  # noqa: E402
import hidden_liq as HL  # noqa: E402
import three_locks as T  # noqa: E402
import turn_entry as TE  # noqa: E402

TFS, NAME = (60, 5, 15, 30), T.NAME
MONTHS = ["2025-12"] + [f"2026-{m:02d}" for m in range(1, 10)]
A0, A1 = np.datetime64("2026-01-01"), np.datetime64("2026-10-01")
QP, STAND, DAYS, DMIN, MEM, MMIN, WAIT_H = .80, 1 / 3, 20, 10, 20, 10, 12
KINDS = ("против упёршихся", "стену пробили", "стена без перевеса (контроль)")
EXITS = ("24 ч, ранний стоп", "4 ч, стоп 3 ATR")
SPR, SWAP, OLD, NRUN, SEED = .25, 1.889, .477, 1000, 20270102
HZ = (1, 4, 12, 24)


def flow(folder):
    b = pd.concat([BG.load("XAUUSDT", m, folder)[["volume", "delta"]] for m in MONTHS]); assert b.index.is_unique and b.index.max() < pd.Timestamp("2026-10-01"); return b


def state(m1, fl, tf):
    """Скользящий час на закрытых свечах tf: сторона давления, стоит ли цена, границы часа. Только прошлое."""
    n = 60 // tf; m = m1[m1.index >= "2025-09-01"]; g = m.index.floor(f"{tf}min"); b = m.groupby(g).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    v = fl.groupby(fl.index.floor(f"{tf}min")).sum().reindex(b.index); whole = (b.index - pd.Series(b.index, index=b.index).shift(n - 1)) == pd.Timedelta(minutes=60 - tf)
    ny = b.index.tz_localize("UTC").tz_convert("America/New_York"); slot = pd.Series(ny.hour * 60 + ny.minute, index=b.index)
    hi, lo = b.high.rolling(n).max(), b.low.rolling(n).min(); mv = b.close - b.open.shift(n - 1); vol, dl = v.volume.rolling(n).sum(), v.delta.rolling(n).sum()
    hi, lo, mv, vol, dl = (x.where(whole) for x in (hi, lo, mv, vol, dl)); usual = lambda x: x.groupby(slot).transform(lambda z: z.shift().rolling(DAYS, min_periods=DMIN).median())
    uv = usual(vol); share = dl / uv.where(uv > 0); day = 23 * 60 // tf; thr = share.abs().rolling(MEM * day, min_periods=MMIN * day).quantile(QP).shift()
    still = (mv.abs() <= STAND * usual(hi - lo)) & thr.notna(); hot = share.abs() >= thr
    return dict(b=b, te=(b.index + pd.Timedelta(minutes=tf)).to_numpy().astype("datetime64[ns]"), bh=hi.to_numpy(), bl=lo.to_numpy(), side=np.sign(share).fillna(0).to_numpy().astype(int), wall=(still & hot).to_numpy(), plain=(still & ~hot & (vol >= uv)).to_numpy(), share=share.to_numpy(), thr=thr.to_numpy())


def events(m1, fl, tf):
    s = state(m1, fl, tf); b = s["b"]; H, L, C = (b[x].to_numpy() for x in ("high", "low", "close")); out = []; life = []
    for w, name in ((s["wall"], 0), (s["plain"], 2)):
        for i, j in HL.boxes(w, H, L, C, s["bh"], s["bl"], WAIT_H * 60 // tf):
            life.append((name, j - i if j > 0 else -1, s["te"][i]))
            if j > 0:
                d = 1 if C[j] > s["bh"][i] else -1; out.append((s["te"][j], d, 2 if name == 2 else (0 if d == -s["side"][i] else 1), s["te"][i], s["side"][i], s["share"][i]))
    e = pd.DataFrame(out, columns=["te", "d", "kind", "t0", "side", "share"]); e = e[(e.te >= A0) & (e.te < A1)].sort_values(["te", "kind"], kind="stable").reset_index(drop=True); return e, life


def half(D, te, h):
    """Сколько минутных баров до выхода через h часов H1 (как в T.Data.window, там 24)."""
    f, last, _, atr, _ = D.window(te)
    if h == 24:
        return f, last, atr
    kb = D.X.at(te)[0]; n = len(D.Ft); end = D.Ft[np.minimum(kb + h, n - 1)] + (te - D.Ft[np.maximum(kb, 0)]); k = np.searchsorted(D.t, end) - 1 - f
    return f, np.where(last >= 0, np.minimum(k, last), -1), atr


def trade(D, f, last, atr, d, x, spr=SPR, swap=SWAP, slip=0.):
    sd = np.maximum(3 * atr, P.MIN_STOP); es = E.esd(1., atr) if x == 0 else np.full(len(f), 1e9)
    R, X, _ = E.early(*D.px, D.nt, f, d, sd, es, 360 if x == 0 else 0, last, spr, slip); ok = X >= 0; R[ok] -= np.where(d[ok] == 1, (D.nt[X[ok]] - D.nt[f[ok]]) * swap / sd[ok], 0.); return R, X


def stat(b):
    eq = np.r_[0, b.R.cumsum()]; m = pd.DatetimeIndex(b.te).month
    return dict(n=len(b), R=b.R.mean(), sd=b.R.std(), total=eq[-1], dd=(np.maximum.accumulate(eq) - eq).max(), h1=b.R[m <= 4].mean(), h2=b.R[m > 4].mean(), mon=int((b.R.groupby(m).sum() > 0).sum()), buy=b.R[b.d == 1].sum(), sell=b.R[b.d == -1].sum())


def selftest(D, m1, fl):
    rng = np.random.default_rng(3); tot = 0; full = {tf: events(m1, fl, tf)[0] for tf in TFS}
    for X in pd.date_range("2026-02-01", "2026-09-25", freq="33D") + pd.Timedelta("11h"):
        for tf in TFS:
            a, b = full[tf], events(m1[m1.index < X], fl[fl.index < X], tf)[0]; a, b = (x[x.te < np.datetime64(X)].reset_index(drop=True) for x in (a, b)); tot += len(a); pd.testing.assert_frame_equal(a, b)
    s = state(m1, fl, 60); te, q = s["te"], np.flatnonzero(s["wall"])[::7]        # простая запись правила на H1, по минутам
    for i in q:
        t1 = pd.Timestamp(te[i]); t0 = t1 - pd.Timedelta("1h"); z = m1[(m1.index >= t0) & (m1.index < t1)]; v = fl[(fl.index >= t0) & (fl.index < t1)]; sh = np.nan
        ny = lambda x: x.tz_localize("UTC").tz_convert("America/New_York").hour; hv = lambda x: fl.loc[x:x + pd.Timedelta("59min")]; w = [x for x in s["b"].index[:i] if ny(x) == ny(t0)][-DAYS:]; sh = v.delta.sum() / np.median([hv(x).volume.sum() for x in w if len(hv(x))])
        assert np.isclose(sh, s["share"][i]) and abs(sh) >= s["thr"][i] and np.sign(sh) == s["side"][i] and z.high.max() == s["bh"][i] and z.low.min() == s["bl"][i]
        usual = np.median([(m1.loc[x:x + pd.Timedelta("59min")].high.max() - m1.loc[x:x + pd.Timedelta("59min")].low.min()) for x in w])
        assert abs(z.close.iloc[-1] - z.open.iloc[0]) <= STAND * usual + 1e-9
    nq = len(q); e = full[60]; te = e.te.to_numpy(); d = e.d.to_numpy().astype(np.int64); o, h, l, c = D.px
    for x in (0, 1):
        f, last, atr = half(D, te, 24 if x == 0 else 4); R, X = trade(D, f, last, atr, d, x)
        for i in rng.choice(np.flatnonzero(last > 10), 60):
            en = o[f[i]] + (SPR if d[i] == 1 else 0); r = None; S3 = max(3 * atr[i], 1.)
            for k in range(last[i] + 1):
                j = f[i] + k; g = min(max(atr[i], 1.), S3) if x == 0 and k < 360 else S3; q = 0 if d[i] == 1 else SPR; op = d[i] * (o[j] - en) - q; wr = (l[j] - en) if d[i] == 1 else en - h[j] - SPR
                if k and op <= -g + 1e-9:
                    r = op; break
                if wr <= -g + 1e-9:
                    r = -g; break
            else:
                r = d[i] * (c[j] - en) - q
            r -= SWAP * (D.nt[j] - D.nt[f[i]]) if d[i] == 1 else 0; assert np.isclose(r / S3, R[i]) and X[i] == j, (i, x)
    print(f"selftest OK: {tot} событий совпали на обрезанных данных, {nq} стен и 120 сделок — с простой записью правила")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--count", action="store_true"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out", default="tester/results/pattern-data/wall-side.csv"); a = ap.parse_args()
    m1 = pd.read_csv(a.m1); m1.index = pd.to_datetime(m1.time, format="%Y.%m.%d %H:%M"); m1 = m1[~m1.index.duplicated()].sort_index()[["open", "high", "low", "close"]]; m1 = m1[(m1.index >= "2025-06-01") & (m1.index < "2026-10-15")]; fl = flow(a.dir); D = T.Data(m1)
    if a.selftest:
        return selftest(D, m1, fl)
    if a.count:
        for tf in TFS:
            e, life = events(m1, fl, tf); w = np.array([x[1] for x in life if x[0] == 0 and x[2] >= A0]); f, last, _ = half(D, e.te.to_numpy(), 24)
            print(NAME[tf], "мест с перевесом", len(w), f"вышли за {WAIT_H} ч {np.mean(w > 0):.0%}", {k: int(((e.kind == i) & (last >= 0)).sum()) for i, k in enumerate(KINDS)}, "первое", str(e.te.min())[:10], "медиана |перевеса|", round(e.share[e.kind < 2].abs().median(), 3), "| против упёршихся по месяцам", e[e.kind == 0].groupby(pd.DatetimeIndex(e[e.kind == 0].te).month).size().to_dict(), "покупок", int((e[e.kind == 0].d == 1).sum()))
        return
    rng = np.random.default_rng(SEED); gt = np.unique(m1.index[(m1.index >= A0) & (m1.index < A1)].floor("15min").to_numpy()).astype("datetime64[ns]"); cell = lambda t: pd.DatetimeIndex(t).month.to_numpy() * 100 + pd.DatetimeIndex(t).hour.to_numpy()
    gok = np.flatnonzero(D.window(gt)[1] >= 0); gc = cell(gt); pool = {k: gok[gc[gok] == k] for k in np.unique(gc)}; fw = D.X.fwd(gt); base = pd.DataFrame(fw).groupby(gc).mean(); rows, maps, side = [], [], []
    for tf in TFS:
        e, _ = events(m1, fl, tf); te = e.te.to_numpy().astype("datetime64[ns]"); d = e.d.to_numpy().astype(np.int64); kind = e.kind.to_numpy(); cc = cell(te); pick = np.array([rng.choice(pool[k], NRUN) if len(pool.get(k, ())) else np.full(NRUN, -1) for k in cc]); mv = d[:, None] * (D.X.fwd(te) - base.reindex(cc).to_numpy())
        for k in range(3):
            z = kind == k; dy = pd.DatetimeIndex(te[z]).normalize()
            for i, h in enumerate(HZ):
                g = pd.Series(mv[z, i]).groupby(dy).sum(); maps.append(dict(tf=NAME[tf], kind=KINDS[k], h=h, n=int(np.isfinite(mv[z, i]).sum()), edge=np.nanmean(mv[z, i]), t=g.sum() / np.sqrt((g ** 2).sum())))
        z = kind < 2; i = 1; v = (mv[z, i] / d[z]) * -e.side.to_numpy()[z]                        # ход против давления после любого выхода из стены
        side.append(f"{NAME[tf]:4s}чем кончается стена: против упёршихся {np.mean(kind[z] == 0):.0%}; ход за 4 ч против давления, любой выход: {np.nanmean(v):+.3f} ATR")
        for x, xn in enumerate(EXITS):
            h = (24, 4)[x]; f, last, atr = half(D, te, h); R, X = trade(D, f, last, atr, d, x); Ro, _ = trade(D, f, last, atr, d, x, swap=OLD); Rh, _ = trade(D, f, last, atr, d, x, spr=.35, slip=.10); gf, gl, ga = half(D, gt, h)
            for k in range(3):
                lk = np.where(kind == k, last, -1); s = TE.pick(f, R, X, lk); b = TE.book(te, d, R, s); i = b.i.to_numpy(); q = pick[i]; dd = np.repeat(d[i], NRUN); qq = q.ravel(); r = trade(D, gf[qq], np.where(qq >= 0, gl[qq], -1), ga[qq], dd, x)[0].reshape(q.shape); r = np.nanmean(r, 0)
                rows.append(dict(tf=NAME[tf], kind=KINDS[k], exit=xn, **stat(b), old_swap=Ro[i].mean(), hard=np.nanmean(Rh[i]), rnd=r.mean(), se=r.std(), z=(r - r.mean()) / r.std(), o=(b.R.mean() - r.mean()) / r.std()))
    test = [r for r in rows if r["kind"] != KINDS[2]]; mx = np.max([r["z"] for r in test], 0); ctl = {(r["tf"], r["exit"]): r["R"] for r in rows if r["kind"] == KINDS[2]}; out = []
    for r in rows:
        t = r["kind"] != KINDS[2]; z, o = r.pop("z"), r.pop("o"); r["p1"] = (np.sum(z >= o) + 1) / (NRUN + 1); r["p"] = (np.sum(mx >= o) + 1) / (NRUN + 1) if t else np.nan
        r["ok"] = bool(t and r["p"] <= .05 and r["n"] >= 40 and r["h1"] > 0 and r["h2"] > 0 and r["mon"] >= 6 and r["R"] > ctl[r["tf"], r["exit"]] and r["hard"] > 0); out.append(r)
    d2 = pd.DataFrame(out); d2.to_csv(a.out, index=False); M = pd.DataFrame(maps); M.to_csv(a.out.replace(".csv", "-map.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print("## Карта: сдвиг в сторону входа сверх обычного для месяца и часа, ATR H1"); print(M.pivot_table(index=["tf", "kind"], columns="h", values=["n", "edge", "t"], sort=False).round(3).to_string()); print("\n".join(side))
    print("\n## Торговля: 16 вариантов и контроль"); print(d2.round(3).to_string(index=False)); print("принято:", int(d2.ok.sum()))


if __name__ == "__main__":
    main()
