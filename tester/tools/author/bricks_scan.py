"""Кирпичики вокруг сетапа «снятие → слом → возврат» (detect.py): считает признаки и исход по минуткам. docs/prereg/2026-12-31-author-bricks.md.

    python3 tester/tools/author/bricks_scan.py --data ПАПКА --out ПАПКА [--outcomes]
ПАПКА: EURUSD.pkl, GBPUSD.pkl, XAUUSD.pkl — минутки UTC (индекс time, open/high/low/close, bid). Без --outcomes исходы не считаются.
Все признаки известны к касанию (свеча t ещё не закрыта — берётся t−1 и раньше)."""
import argparse, os, sys, time
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, os.path.dirname(__file__))
import detect as DD  # noqa: E402

SPREAD = {"EURUSD": .00007, "GBPUSD": .00010, "XAUUSD": .20}
# рынки второй проверки (docs/prereg/2026-12-31-bricks-new-markets.md)
NEW = {"USDJPY": .009, "AUDUSD": .00008, "USDCAD": .00009, "USDCHF": .00010, "NZDUSD": .00012, "EURJPY": .012, "US500": .6, "USTEC": 1.8, "US30": 2.5, "XAGUSD": .03}
COST = {**SPREAD, **NEW}
HOLD = pd.Timestamp("2026-10-16"); TFS = (1, 3, 5, 15, 60)
UP = {1: (15, 60), 3: (15, 60), 5: (15, 60), 15: (60, 240), 60: (240, 1440)}


def rs(m, tf):
    if tf == 1: return m
    return m.resample(f"{tf}min", label="left", closed="left", origin="epoch").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


@njit(cache=True)
def structure(h, l, c, L):
    """+1 после закрытия выше последнего подтверждённого свинг-хая, −1 — ниже свинг-лоя; значение на закрытии свечи i."""
    n = len(c); s = np.zeros(n); H = np.nan; Lo = np.nan; cur = 0.
    for i in range(n):
        k = i - L
        if k >= L:
            if h[k] == h[k - L:i + 1].max(): H = h[k]
            if l[k] == l[k - L:i + 1].min(): Lo = l[k]
        if c[i] > H: cur = 1.
        elif c[i] < Lo: cur = -1.
        s[i] = cur
    return s


@njit(cache=True)
def zones(o, h, l, c, maxbars):
    """Бычьи FVG и OB ТФ: (бар готовности, низ, верх, бар пробоя закрытием)."""
    out = []; n = len(o)
    for k in range(2, n):
        for z in range(2):
            if z == 0:
                if not l[k] > h[k - 2]: continue
                b, t = h[k - 2], l[k]
            else:
                if not (c[k - 1] < o[k - 1] and c[k] > h[k - 1]): continue
                b, t = l[k - 1], o[k - 1]
            e = min(k + maxbars, n - 1)
            for q in range(k + 1, e + 1):
                if c[q] < b: e = q; break
            out.append((k, b, t, e))
    return out


@njit(cache=True)
def in_zone(zk, zb, zt, ze, kx, x, xl):
    """Лежит ли x (минимум снятия) в живой зоне: готова до kx, ещё не пробита к kx−1; xl — минимум свечей перед снятием не нужен."""
    r = np.zeros(len(kx), np.bool_); j0 = 0
    for i in range(len(kx)):
        hi = np.searchsorted(zk, kx[i]); 
        for j in range(hi - 1, max(hi - 260, -1), -1):
            if ze[j] >= kx[i] and zb[j] <= x[i] <= zt[j]: r[i] = True; break
    return r


@njit(cache=True)
def outcome(o, h, l, c, f0, f1, side, e, S, T, cap, sp):
    """Лимит e с минуты f0 до f1; S стоп, T цель; bid-бары. Возврат: R, минута входа, минута выхода, причина (1 тейк, −1 стоп, 0 срок), 9 — не залит."""
    n = len(e); R = np.full(n, np.nan); A = np.full(n, -1); X = np.full(n, -1); W = np.full(n, 9); N = len(o)
    for i in range(n):
        s = side[i]; f = -1
        for k in range(f0[i], min(f1[i], N)):
            if (s == 1 and l[k] + sp <= e[i]) or (s == -1 and h[k] >= e[i]): f = k; break
        if f < 0: continue
        sd = abs(e[i] - S[i]); A[i] = f; done = False; last = min(f + cap, N - 1)
        for k in range(f, last + 1):
            if s == 1: st = l[k] <= S[i]; tp = h[k] >= T[i] and k > f
            else: st = h[k] + sp >= S[i]; tp = l[k] + sp <= T[i] and k > f
            if st:
                px = S[i]
                if k > f:
                    px = min(o[k], S[i]) if s == 1 else max(o[k] + sp, S[i])
                R[i] = s * (px - e[i]) / sd; W[i] = -1; X[i] = k; done = True; break
            if tp: R[i] = abs(T[i] - e[i]) / sd; W[i] = 1; X[i] = k; done = True; break
        if not done:
            px = c[last] + (0. if s == 1 else sp); R[i] = s * (px - e[i]) / sd; W[i] = 0; X[i] = last
    return R, A, X, W


@njit(cache=True)
def target(ph, h, t, look, e, hi, sd, rmin, rmax):
    """Ближайший неснятый свинг-хай (сила 5) выше верха импульса с RR в [rmin, rmax]; ещё — сколько мелких неснятых хаёв по пути."""
    n = len(t); T = np.full(n, np.nan); K = np.zeros(n, np.int64)
    for i in range(n):
        top = hi[i]; cnt = 0; best = np.nan
        for j in range(t[i] - 1, max(t[i] - look, 5), -1):
            if h[j] > top:
                if ph[j] and j <= t[i] - 6:
                    r = (h[j] - e[i]) / sd[i]
                    if r > rmax: break
                    cnt += 1
                    if r >= rmin: best = h[j]; break
                top = h[j]
        T[i] = best; K[i] = cnt
    return T, K


def features(m, tf, sym, partner=None):
    b = rs(m, tf); a = DD.setups(b, L=2)
    # одна заявка на событие: самый мелкий возврат (первая зона на пути цены)
    a["ord"] = -a.side * a.e; a = a.sort_values(["side", "x", "s", "ord"], kind="stable")
    g = a.groupby(["side", "x", "s"], sort=False); near = g.e.transform("first"); atrs = (b.high - b.low).rolling(20).mean().to_numpy()
    a["atr"] = atrs[a.s]; a["conf"] = sum((np.abs(a[k] - near) <= .15 * a.atr).astype(int) for k in ("mss", "kf", "ko")); a = g.head(1).copy() if False else a[~a.duplicated(["side", "x", "s"])].copy()
    ix = b.index; o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close")); t, x, s, side = (a[k].to_numpy() for k in ("t", "x", "s", "side"))
    a["time"] = ix[t]; a["t_x"] = ix[x]; a["t_st"] = ix[a.st] + pd.Timedelta(minutes=tf); a["tf"] = tf; a["sym"] = sym
    ny = pd.DatetimeIndex(a.time).tz_localize("UTC").tz_convert("America/New_York"); hr = ny.hour.to_numpy(); a["nyh"] = hr
    a["ldn"] = (hr >= 2) & (hr < 5); a["ny"] = (hr >= 7) & (hr < 10); a["sb"] = np.isin(hr, (3, 10, 14))
    X, e, hi = a.X.to_numpy(), a.e.to_numpy(), a.hi.to_numpy(); atr = a.atr.to_numpy()
    a["retr"] = np.abs(hi - e) / np.abs(hi - X); a["shallow"] = a.retr <= .5; a["quick"] = t - a.st.to_numpy() <= 10; a["fast"] = s - x <= 3
    a["disp"] = np.abs(c[s] - o[s]) >= 1.2 * atr; a["hasfvg"] = a.kind.isin((0, 3)) | a.ftop.notna()      # разрыв известен до того, как заявка могла исполниться
    a["multi"] = a.nsw >= 3; a["old"] = x - a.levb.to_numpy() >= 30; a["wick"] = side * (c[x] - a.lev.to_numpy()) > 0; a["leg"] = np.abs(hi - X) / atr
    # старшие ТФ: структура и зоны
    tm = a.time.to_numpy()
    for nm, w, L in (("h1s", 60, 3), ("h4s", 240, 3), ("d1s", 1440, 3)):
        B = rs(m, w); st = structure(B.high.to_numpy(), B.low.to_numpy(), B.close.to_numpy(), L); k = np.searchsorted((B.index + pd.Timedelta(minutes=w)).to_numpy(), tm, side="right") - 1
        a[nm] = np.where(k >= 0, st[np.clip(k, 0, None)], 0) * side > 0
    for nm, w in zip(("z1", "z2"), UP[tf]):
        B = rs(m, w); q = np.zeros(len(a), bool); kx = np.searchsorted(B.index.to_numpy(), a.t_x.to_numpy(), side="right") - 1     # свеча старшего ТФ, в которой минимум; зона должна быть готова раньше
        for sd in (1, -1):
            O, Hh, Ll, Cc = (B[k].to_numpy() for k in ("open", "high", "low", "close"))
            if sd == -1: O, Hh, Ll, Cc = -O, -Ll, -Hh, -Cc
            z = np.array(zones(O, Hh, Ll, Cc, 120)); mk = side == sd
            q[mk] = in_zone(z[:, 0].astype(np.int64), z[:, 1], z[:, 2], z[:, 3].astype(np.int64), kx[mk], sd * X[mk], X[mk])
        a[nm] = q
    # день: открытие 00:00 NY, диапазон 24 ч, вчера, Азия 20–00, Лондон 02–05
    mt = m.index.tz_localize("UTC").tz_convert("America/New_York"); wall = mt.tz_localize(None); day = (wall + pd.Timedelta("7h")).normalize()      # торговый день с 17:00 NY
    mh = wall.hour.to_numpy(); D = pd.DataFrame(dict(day=day, h=m.high.to_numpy(), l=m.low.to_numpy(), o=m.open.to_numpy(), hh=mh)); dd = D.groupby("day").agg(h=("h", "max"), l=("l", "min")); pv = dd.shift(1)
    asia = D[D.hh >= 20].groupby("day").agg(h=("h", "max"), l=("l", "min")); lon = D[(D.hh >= 2) & (D.hh < 5)].groupby("day").agg(h=("h", "max"), l=("l", "min")); mid = D[D.hh < 17].groupby("day").o.first()
    xw = pd.DatetimeIndex(a.t_x).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); xd = (xw + pd.Timedelta("7h")).normalize(); xh = xw.hour.to_numpy(); prev = side * 0 + np.where(side == 1, l[x - 1], h[x - 1])
    def lvl(T, okh):      # уровень сессии снят этой ногой: уровень между снятием и ценой слома, сессия закончилась
        v = np.where(side == 1, T.l.reindex(xd).to_numpy(), T.h.reindex(xd).to_numpy()); return okh & (side * (v - X) > 0) & (side * (a.mss.to_numpy() - v) > 0)
    a["pdl"] = lvl(pv, np.ones(len(a), bool)); a["asw"] = lvl(asia, xh < 17); a["lsw"] = lvl(lon, (xh >= 5) & (xh < 17)); a["sess"] = a.pdl | a.asw | a.lsw
    mo = mid.reindex((pd.DatetimeIndex(a.time).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None) + pd.Timedelta("7h")).normalize()).to_numpy(); eh = hr; a["mid0"] = np.where(eh < 17, side * (mo - e) > 0, False)
    H1 = rs(m, 60); hh24 = H1.high.rolling(24).max().to_numpy(); ll24 = H1.low.rolling(24).min().to_numpy(); k = np.searchsorted((H1.index + pd.Timedelta("1h")).to_numpy(), a.t_x.to_numpy(), side="right") - 1; k = np.clip(k, 0, None)
    a["disc"] = side * ((hh24[k] + ll24[k]) / 2 - X) > 0
    # своё: тихое место — 6 часов перед снятием узкие; растяжение — ход 24 ч в сторону сделки
    hr1 = (H1.high - H1.low).rolling(14).mean().to_numpy(); box = (H1.high.rolling(6).max() - H1.low.rolling(6).min()).to_numpy() / hr1; cl = H1.close.to_numpy(); mv = (cl - np.roll(cl, 24)) / hr1
    a["box6"] = box[k]; a["mv24"] = mv[k] * side; a["quiet"] = a.box6 <= 2.2; a["calm"] = a.mv24.abs() <= 2.
    # встречный FVG, через который прошёл слом (инверсия), накрывает вход
    a["ifvg"] = False
    for sd in (1, -1):
        O, Hh, Ll, Cc = (o, h, l, c) if sd == 1 else (-o, -l, -h, -c); mk = np.flatnonzero(side == sd); r = np.zeros(len(mk), bool)
        a.iloc[mk, a.columns.get_loc("ifvg")] = inv(Hh, Ll, x[mk], s[mk], sd * e[mk], atr[mk], Cc)
    sp = COST[sym]; far = np.maximum(.6 * np.abs(e - X), 4 * sp); a["sd"] = far; a["sdx"] = np.maximum(np.abs(e - X) + .1 * atr, 4 * sp)
    a["T"] = np.nan; a["npath"] = 0
    for sd in (1, -1):
        Hh = h if sd == 1 else -l; ph = DD.pivots(-Hh, 5); mk = side == sd; T, K = target(ph, Hh, t[mk], 300, sd * e[mk], sd * hi[mk], far[mk], 2.5, 8.); a.loc[mk, "T"] = sd * T; a.loc[mk, "npath"] = K
    a["dol"] = a["T"].notna(); a["lrl"] = a.npath >= 2; a["conf2"] = a.conf >= 2; a["isob"] = a.kind == 1; a["isfvg"] = a.kind.isin((0, 3)); a["ismss"] = a.kind == 2
    # SMT: парная валюта свой минимум не обновила
    a["smt"] = False
    if partner is not None:
        P = rs(partner, tf).reindex(ix).ffill(); pl, phh = P.low.to_numpy(), P.high.to_numpy(); lb = a.levb.to_numpy()
        w = lambda f, i, fn: fn.reduce([f[np.clip(i + q, 0, len(f) - 1)] for q in (-2, -1, 0, 1, 2)])
        up = w(pl, x, np.fmin) > w(pl, lb, np.fmin); dn = w(phh, x, np.fmax) < w(phh, lb, np.fmax); a["smt"] = np.where(side == 1, up, dn) & (s >= x + 2)
    return a.sort_values("time").reset_index(drop=True), b


@njit(cache=True)
def inv(h, l, x, s, e, atr, c):
    """Медвежий FVG спуска (25 свечей до минимума), закрытый телом к слому, накрывает вход или его верх у входа."""
    r = np.zeros(len(x), np.bool_)
    for i in range(len(x)):
        for q in range(x[i], max(x[i] - 25, 2), -1):
            if h[q] < l[q - 2] and c[s[i]] > l[q - 2] and h[q] - .1 * atr[i] <= e[i] <= l[q - 2] + .1 * atr[i]: r[i] = True; break
    return r


def outcomes(a, m, sym, tf, rng=None, cap=1440):
    o, h, l, c = (m[k].to_numpy(float) for k in ("open", "high", "low", "close")); ti = m.index.to_numpy(); sp = COST[sym]
    side, e = a.side.to_numpy(), a.e.to_numpy(); f0 = np.searchsorted(ti, a.t_st.to_numpy()); f1 = np.searchsorted(ti, a.t_st.to_numpy() + np.timedelta64(60 * tf, "m"))
    for nm, sd, T in (("A", a.sd.to_numpy(), a["T"].to_numpy()), ("F", a.sd.to_numpy(), e + 4 * side * a.sd.to_numpy()), ("X", a.sdx.to_numpy(), e + 3 * side * a.sdx.to_numpy())):
        S = e - side * sd; ok = np.isfinite(T); R, F, Xx, W = outcome(o, h, l, c, f0, np.where(ok, f1, f0), side, e, S, np.where(ok, T, 0.), cap, sp); a["R" + nm], a["f" + nm], a["x" + nm], a["w" + nm] = R, F, Xx, W
    # контроль: тот же стоп и RR, вход по рынку в ту же минуту суток (по Нью-Йорку), случайный торговый день ±60 дней
    if rng is not None:
        wall = m.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); key = wall.to_numpy()
        for nm, sd, rr in (("A", a.sd.to_numpy(), np.abs(a["T"].to_numpy() - e) / a.sd.to_numpy()), ("F", a.sd.to_numpy(), np.full(len(a), 4.)), ("X", a.sdx.to_numpy(), np.full(len(a), 3.))):
            f = a["f" + nm].to_numpy(); ok = np.flatnonzero(f >= 0); tot = np.zeros(len(a)); cnt = np.zeros(len(a))
            for _ in range(4):
                want = key[f[ok]] + rng.integers(-60, 61, len(ok)) * np.timedelta64(1, "D"); j = np.clip(np.searchsorted(key, want), 0, len(o) - 2); good = np.abs(key[j] - want) <= np.timedelta64(10, "m")
                q = ok[good]; j = j[good]; ee = o[j] + np.where(side[q] == 1, sp, 0.); R, *_ = outcome(o, h, l, c, j, j + 1, side[q], np.where(side[q] == 1, 1e9, -1e9), ee, ee, cap, sp) if False else mkt(o, h, l, c, j, side[q], ee, sd[q], rr[q], cap, sp)
                tot[q] += R; cnt[q] += 1
            a["C" + nm] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return a


@njit(cache=True)
def mkt(o, h, l, c, j, side, e, sd, rr, cap, sp):
    n = len(j); R = np.zeros(n); N = len(o)
    for i in range(n):
        s = side[i]; S = e[i] - s * sd[i]; T = e[i] + s * rr[i] * sd[i]; last = min(j[i] + cap, N - 1); done = False
        for k in range(j[i], last + 1):
            if s == 1: st = l[k] <= S; tp = h[k] >= T
            else: st = h[k] + sp >= S; tp = l[k] + sp <= T
            if st:
                px = S if k == j[i] else (min(o[k], S) if s == 1 else max(o[k] + sp, S)); R[i] = s * (px - e[i]) / sd[i]; done = True; break
            if tp: R[i] = rr[i]; done = True; break
        if not done: R[i] = s * (c[last] + (0. if s == 1 else sp) - e[i]) / sd[i]
    return R, None


BR = "d1s h4s h1s disc mid0 z1 z2 sess pdl asw lsw multi old wick disp hasfvg fast ldn ny sb conf2 ifvg shallow quick isob isfvg ismss dol lrl smt quiet calm".split()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--outcomes", action="store_true"); ap.add_argument("--sym"); ap.add_argument("--tf", type=int); a = ap.parse_args()
    for sym in ([a.sym] if a.sym else SPREAD):
        m = pd.read_pickle(f"{a.data}/{sym}.pkl"); assert m.index.max() < HOLD, "в файле холдаут"; pr = {"EURUSD": "GBPUSD", "GBPUSD": "EURUSD"}.get(sym); p = pd.read_pickle(f"{a.data}/{pr}.pkl") if pr else None
        for tf in ((a.tf,) if a.tf else TFS):
            t0 = time.time(); f, _ = features(m, tf, sym, p)
            if a.outcomes: f = outcomes(f, m, sym, tf, np.random.default_rng(20261231 + tf))
            f.to_pickle(f"{a.out}/{sym}_{tf}.pkl"); print(sym, tf, len(f), f"{time.time() - t0:.0f}s", " ".join(f"{k}:{f[k].mean():.2f}" for k in BR), flush=True)


if __name__ == "__main__": main()
