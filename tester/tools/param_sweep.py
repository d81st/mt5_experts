"""Перебор параметров двух кандидатов (Alchemist H1, пробой Азии) против их замороженных настроек — по
предрегистрации docs/prereg/2026-12-19-param-sweep.md. Данные строго до 2026-10-15 (холдаут не читается).

Движок один для обоих ботов: окна цен после входа как матрицы (сделка × бар), всё в R от стопа:
  * стоп — уровень s (−1 R; у безубытка/SYNC — поднимается по лучшей цене ПРЕДЫДУЩИХ баров);
  * тейк T R (или нет); выход по времени — закрытие последнего бара окна;
  * на баре: гэп открытием за стоп → выход по открытию; касание стопа → по стопу; гэп за тейк → по открытию;
    касание тейка → по тейку (бар, задевший и стоп, и тейк, — стоп);
  * спред 0.25 USD (покупка по Ask; стоп и тейк продажи — по Ask), своп покупки за ночёвки (среда тройная).
Одна позиция за раз; у пробоя Азии ещё и одна сделка в день (сигнал при открытой позиции день не тратит).

A — Alchemist: часовые бары Exness 2017 — 2026-10-06 (грубое исполнение по H1, как alch_h1_history.py);
    подтверждение лучшего — минутный путь 2023 — 2026-10-15 (`--fine`).
B — пробой Азии: минутки Exness 2023 — 2026-10-15 (как constructor.py).

    python3 tester/tools/param_sweep.py --h1 bars_XAUUSDm_H1.csv --m1 bars_XAUUSDm_M1.csv run --bot A --out a.pkl
    python3 tester/tools/param_sweep.py ... run --bot B --out b.pkl
    python3 tester/tools/param_sweep.py ... report --bot A --res a.pkl     # критерии предрегистрации
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import screen as S  # noqa: E402
from structure import d1_ema_on, htf_on  # noqa: E402

CUT = pd.Timestamp("2026-10-16")
SPREAD = 0.25
SWAP = 0.49                 # USD на унцию за ночь (спецификация Exness: −49.08 USD на лот)
MIN_STOP = 1.0              # MinSLPoints = 1000
BE_OFFSET = 0.175           # BreakevenOffsetPoints = 175
SEED = 20261219
BOOT = 5000
A_PERIODS = [("2017–18", "2017-01-01", "2019-01-01"), ("2019–20", "2019-01-01", "2021-01-01"),
             ("2021–22", "2021-01-01", "2023-01-01"), ("2023–24", "2023-01-01", "2025-01-01"),
             ("2025–26", "2025-01-01", "2026-10-16")]
B_PERIODS = [("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"),
             ("2025", "2025-01-01", "2026-01-01"), ("2026", "2026-01-01", "2026-10-16")]


# ── сетки (как в предрегистрации) ─────────────────────────────────────

A_BASE = dict(ma=200, hma=21, use_hma=True, cci_n=20, cci=100, use_cci=True, htf="H4", htf_ema=50,
              d1="struct", d1_len=5, side=1, atr_n=14, mult=3.0, exit="x24", regime=False)
A_STOPS = [1.5, 2.0, 3.0, 4.0, 5.0]
A_EXITS = ["x6", "x12", "x24", "x48", "x96", "tp2", "tp3", "tp5", "be1", "sync1"]
A_STAGE2 = {"ma": [100, 150, 200, 250, 300], "hma": [9, 14, 21, 34, 55], "cci": [0, 50, 75, 100, 125, 150, 200],
            "cci_n": [14, 20, 30], "htf_ema": [20, 50, 100], "d1_len": [3, 4, 5, 6, 8], "atr_n": [7, 14, 21],
            "use_hma": [True, False], "use_cci": [True, False], "htf": ["H4", "D1", "off"],
            "regime": [False, True]}

B_BASE = dict(asia_end=7, entry_end=11, tf=15, min_box=3.0, max_box=0.0, buf=0.2, sl_buf=0.2, stop="opp",
              side=0, exit="tp5")
B_EXITS = ["tp2", "tp3", "tp4", "tp5", "tp7", "tp10", "close20", "t24", "be1tp5", "sync1"]
B_STAGE2 = {"min_box": [0.0, 3.0, 5.0, 8.0, 12.0], "max_box": [0.0, 100.0, 60.0, 40.0],
            "buf": [0.0, 0.1, 0.2, 0.5, 1.0], "sl_buf": [0.0, 0.2, 0.5, 1.0], "entry_end": [9, 10, 11, 12, 13],
            "asia_end": [6, 7, 8], "tf": [5, 15, 30]}


def a_variants():
    out = []
    for mult in A_STOPS:
        for ex in A_EXITS:
            for side in (1, 0):
                for d1 in ("struct", "ema", "off"):
                    v = dict(A_BASE, mult=mult, exit=ex, side=side, d1=d1)
                    out.append(("s1", v))
    for k, vals in A_STAGE2.items():
        for x in vals:
            if x != A_BASE[k]:
                out.append(("s2:" + k, dict(A_BASE, **{k: x})))
    return out


def b_variants():
    out = []
    for ex in B_EXITS:
        for stop in ("opp", "mid"):
            for side in (0, 1):
                out.append(("s1", dict(B_BASE, exit=ex, stop=stop, side=side)))
    for k, vals in B_STAGE2.items():
        for x in vals:
            if x != B_BASE[k]:
                out.append(("s2:" + k, dict(B_BASE, **{k: x})))
    return out


def vkey(v):
    return tuple(sorted(v.items()))


# ── выход сделок (матрицы в R) ────────────────────────────────────────

def parse_exit(ex, unit_bars):
    """→ (окно в барах или None, тейк R или None, трейлинг (вид, порог) или None, особый выход)."""
    if ex.startswith("x"):
        return int(ex[1:]), None, None, None
    if ex.startswith("t") and ex[1:].isdigit():
        return int(ex[1:]) * unit_bars, None, None, None
    if ex == "close20":
        return None, None, None, "close20"
    if ex.startswith("be1tp"):
        return None, float(ex[5:]), ("be", 1.0), None
    if ex.startswith("tp"):
        return None, float(ex[2:]), None, None
    if ex.startswith("be"):
        return 24 * unit_bars, None, ("be", float(ex[2:])), None
    if ex.startswith("sync"):
        return None, None, ("sync", float(ex[4:])), None
    raise ValueError(ex)


def resolve(U, D, O, C, last, d, sd, tp, trail, nights_cost):
    """U, D, O, C — матрицы цен (сделка × бар), last — индекс последнего бара окна у каждой сделки.
    Возврат: R с издержками, индекс бара выхода (в окне)."""
    n, W = U.shape
    k = np.arange(W)[None, :]
    inside = k <= last[:, None]
    # в R: для покупки цены Bid против входа по Ask; для продажи — Ask (+спред) против входа по Bid
    sgn = d[:, None].astype(float)
    hi_r = np.where(sgn > 0, U, -(D + SPREAD))          # «в нашу сторону», в USD от нуля (вход — 0)
    lo_r = np.where(sgn > 0, D, -(U + SPREAD))          # «против нас»
    op_r = np.where(sgn > 0, O, -(O + SPREAD))
    cl_r = np.where(sgn > 0, C, -(C + SPREAD))
    sdc = sd[:, None]
    up, dn, op, cl = hi_r / sdc, lo_r / sdc, op_r / sdc, cl_r / sdc
    up = np.where(inside, up, -np.inf)
    s = np.full((n, W), -1.0)
    if trail is not None:
        kind, a = trail
        best = np.maximum.accumulate(up, axis=1)
        prev = np.concatenate([np.full((n, 1), -np.inf), best[:, :-1]], axis=1)
        if kind == "be":
            s = np.where(prev >= a, BE_OFFSET / sdc, -1.0)
        else:
            s = np.where(prev >= a, np.maximum(0.0, prev - 1.0), -1.0)
    first = k > 0
    g_stop = first & (op <= s)
    stop = dn <= s
    ev = g_stop | stop
    if tp is not None:
        g_tp = first & (op >= tp)
        hit_tp = up >= tp
        ev = ev | g_tp | hit_tp
    ev &= inside
    any_ev = ev.any(axis=1)
    kk = np.where(any_ev, np.argmax(ev, axis=1), last)
    rows = np.arange(n)
    r = cl[rows, kk].copy()
    gs, st = g_stop[rows, kk], stop[rows, kk]
    sv = s[rows, kk]
    r = np.where(any_ev & gs, op[rows, kk], np.where(any_ev & st, sv, r))
    if tp is not None:
        gt = g_tp[rows, kk] & ~gs & ~st
        ht = hit_tp[rows, kk] & ~gs & ~st & ~gt
        r = np.where(any_ev & gt, op[rows, kk], np.where(any_ev & ht, tp, r))
    r = r - np.where(d == 1, nights_cost(kk) * SWAP / sd, 0.0)
    return r, kk


class Windows:
    """Окна цен после входа: строки — кандидаты (бар входа f), столбцы — бары f … f+W−1 (в USD от цены входа)."""

    def __init__(self, t, o, h, l, c, nights, f, d, W):
        self.f, self.d = f, d
        idx = f[:, None] + np.arange(W)[None, :]
        self.ok = idx < len(o)
        idx = np.minimum(idx, len(o) - 1)
        entry = (o[f] + np.where(d == 1, SPREAD, 0.0))[:, None]   # покупка — по Ask, продажа — по Bid
        # цены Bid относительно входа; сторона и спред продажи учитываются в resolve
        self.U, self.D, self.O, self.C = h[idx] - entry, l[idx] - entry, o[idx] - entry, c[idx] - entry
        self.nights = nights
        self.idx = idx

    def run(self, sd, last, tp, trail):
        n = len(self.f)
        U, D, O, C = self.U, self.D, self.O, self.C

        def nights_cost(kk):
            return self.nights[self.idx[np.arange(n), kk]] - self.nights[self.f]
        return resolve(U, D, O, C, last, self.d, sd, tp, trail, nights_cost)


def nights_of(times):
    tt = pd.DatetimeIndex(times)
    date = tt.normalize().to_numpy()
    dow = tt.dayofweek.to_numpy()
    ch = np.zeros(len(tt))
    ch[1:] = np.where(date[1:] != date[:-1], np.where(dow[:-1] == 2, 3, 1), 0)
    return np.cumsum(ch)


def one_position(f, ie, group=None):
    order = np.argsort(f, kind="stable")
    out, busy, used = [], -1, set()
    for i in order:
        g = -1 if group is None else int(group[i])
        if f[i] > busy and (g < 0 or g not in used):
            out.append(i); busy = ie[i]
            if g >= 0:
                used.add(g)
    return np.array(out, int)


# ── A: Alchemist ──────────────────────────────────────────────────────

class AData:
    def __init__(self, h1, fine_m1=None):
        h1 = h1[h1.index < CUT]
        self.h1 = h1
        self.F = S.Frame(h1[["open", "high", "low", "close"]], "H1")
        self.D1 = S.resample(h1, "1D")
        self.nights = nights_of(self.F.t)
        self.cache = {}
        self.fine = fine_m1           # минутки для подтверждения (DataFrame с индексом time)

    def signals(self, v):
        key = (v["ma"], v["hma"], v["use_hma"], v["cci_n"], v["cci"], v["use_cci"], v["htf"], v["htf_ema"])
        if key not in self.cache:
            F = self.F
            if v["htf"] == "off":
                up = dn = np.ones(F.n)
            else:
                H = S.resample(self.h1, "4h" if v["htf"] == "H4" else "1D")
                e = H["close"].ewm(span=v["htf_ema"], adjust=False).mean()
                lag = H.index + (pd.Timedelta("4h") if v["htf"] == "H4" else pd.Timedelta("1D"))
                upS = pd.Series((H["close"] > e).astype(float).to_numpy(), index=lag)
                dnS = pd.Series((H["close"] < e).astype(float).to_numpy(), index=lag)
                # как AlchemistSignal.mqh: последний бар старшего ТФ, закрытый к НАЧАЛУ сигнального бара
                up = upS.reindex(F.t, method="ffill").fillna(0).to_numpy()
                dn = dnS.reindex(F.t, method="ffill").fillna(0).to_numpy()
            sig = S.alch_signals(F, up, dn, v["ma"], v["hma"], v["cci"], use_h4=True, use_hma=v["use_hma"],
                                 use_cci=v["use_cci"], cc=S.cci(F, v["cci_n"]))
            self.cache[key] = np.array(sig, int).reshape(-1, 2)
        return self.cache[key]

    def d1dir(self, v):
        key = ("d1", v["d1"], v["d1_len"])
        if key not in self.cache:
            if v["d1"] == "struct":
                self.cache[key] = htf_on(self.F, self.D1, "1D", v["d1_len"])
            elif v["d1"] == "ema":
                self.cache[key] = d1_ema_on(self.F, self.D1, 50)
            else:
                self.cache[key] = None
        return self.cache[key]

    def regime_ok(self):
        key = ("regime",)
        if key not in self.cache:
            c = self.D1["close"].to_numpy()
            path = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(20).sum().to_numpy()
            er = np.abs(c - np.roll(c, 20)) / np.where(path > 0, path, np.nan)
            er[:20] = np.nan
            s = pd.Series(er >= 0.3, index=self.D1.index + pd.Timedelta("1D"))
            self.cache[key] = s.reindex(self.F.t + pd.Timedelta("1h"), method="ffill").fillna(False).to_numpy().astype(bool)
        return self.cache[key]


def a_trades(A, v, spread=None):
    """Сделки варианта: DataFrame (время входа, направление, R)."""
    global SPREAD
    old = SPREAD
    if spread is not None:
        SPREAD = spread
    try:
        F = A.F
        sig = A.signals(v)
        i, d = sig[:, 0], sig[:, 1]
        m = i < F.n
        if v["side"] == 1:
            m &= d == 1
        dd = A.d1dir(v)
        if dd is not None:
            m &= dd[np.maximum(i - 1, 0)] == d
        if v["regime"]:
            m &= A.regime_ok()[np.maximum(i - 1, 0)]
        atr = F.atr(v["atr_n"])
        sdv = v["mult"] * atr[np.maximum(i - 1, 0)]
        m &= np.isfinite(sdv)
        i, d, sdv = i[m], d[m], np.maximum(sdv[m], MIN_STOP)
        N, tp, trail, _ = parse_exit(v["exit"], 1)
        if N is None:
            N = 120
        W = N
        full = i + N - 1 < F.n
        i, d, sdv = i[full], d[full], sdv[full]
        win = Windows(F.t, F.o, F.h, F.l, F.c, A.nights, i, d, W)
        r, kk = win.run(sdv, np.full(len(i), N - 1), tp, trail)
        sel = one_position(i, i + kk)
        return pd.DataFrame({"t": F.t[i[sel]], "d": d[sel], "R": r[sel]})
    finally:
        SPREAD = old


def a_trades_fine(A, v):
    """То же на минутном пути 2023 — 2026-10-15: сигнал по H1 из минуток, исполнение по минутам."""
    m1 = A.fine
    h1 = S.resample(m1, "1h")
    sub = AData(h1)
    F = sub.F
    sig = sub.signals(v)
    i, d = sig[:, 0], sig[:, 1]
    m = i < F.n
    if v["side"] == 1:
        m &= d == 1
    dd = sub.d1dir(v)
    if dd is not None:
        m &= dd[np.maximum(i - 1, 0)] == d
    if v["regime"]:
        m &= sub.regime_ok()[np.maximum(i - 1, 0)]
    atr = F.atr(v["atr_n"])
    sdv = v["mult"] * atr[np.maximum(i - 1, 0)]
    m &= np.isfinite(sdv) & (F.t[np.minimum(i, F.n - 1)] >= pd.Timestamp("2023-01-03"))
    i, d, sdv = i[m], d[m], np.maximum(sdv[m], MIN_STOP)
    N, tp, trail, _ = parse_exit(v["exit"], 1)
    if N is None:
        N = 120
    full = i + N - 1 < F.n
    i, d, sdv = i[full], d[full], sdv[full]
    t = m1.index.to_numpy()
    f = np.searchsorted(t, F.t[i].to_numpy())
    end_t = (F.t[i + N - 1] + pd.Timedelta("1h")).to_numpy()
    last_abs = np.searchsorted(t, end_t) - 1
    last = last_abs - f
    W = int(last.max()) + 1
    nights = nights_of(m1.index)
    o, h, l, c = (m1[x].to_numpy() for x in ("open", "high", "low", "close"))
    res_r, res_k = np.zeros(len(f)), np.zeros(len(f), int)
    for a in range(0, len(f), 300):                  # кусками: окно до ~7200 минут
        sl = slice(a, a + 300)
        win = Windows(t, o, h, l, c, nights, f[sl], d[sl], W)
        r, kk = win.run(sdv[sl], last[sl], tp, trail)
        res_r[sl], res_k[sl] = r, kk
    sel = one_position(f, f + res_k)
    return pd.DataFrame({"t": pd.DatetimeIndex(t[f[sel]]), "d": d[sel], "R": res_r[sel]})


# ── B: пробой Азии ────────────────────────────────────────────────────

class BData:
    def __init__(self, m1):
        m1 = m1[(m1.index >= "2023-01-01") & (m1.index < CUT)]
        self.m1 = m1
        self.t = m1.index.to_numpy()
        self.o, self.h, self.l, self.c = (m1[x].to_numpy() for x in ("open", "high", "low", "close"))
        self.nights = nights_of(m1.index)
        self.cache = {}

    def candidates(self, v):
        key = (v["asia_end"], v["entry_end"], v["tf"], v["min_box"], v["max_box"], v["buf"], v["sl_buf"], v["stop"])
        if key in self.cache:
            return self.cache[key]
        F = S.Frame(S.resample(self.m1, f"{v['tf']}min"), "M")
        day = F.t.normalize()
        m = F.t.hour < v["asia_end"]
        a = F.df[m].groupby(day[m]).agg({"high": "max", "low": "min"}).reindex(day)
        hi, lo = a["high"].to_numpy(), a["low"].to_numpy()
        tod = (F.t.hour * 60 + F.t.minute).to_numpy()
        dnum = day.to_numpy().astype("datetime64[D]").astype(np.int64)
        start, end = v["asia_end"] * 60, v["entry_end"] * 60 - v["tf"] * 2
        step = pd.Timedelta(minutes=v["tf"])
        out = []
        for j in range(F.n - 1):
            if not (start <= tod[j] <= end) or not np.isfinite(hi[j]):
                continue
            box = hi[j] - lo[j]
            if box < v["min_box"] or (v["max_box"] > 0 and box > v["max_box"]):
                continue
            if F.t[j + 1] - F.t[j] != step:
                continue
            mid = (hi[j] + lo[j]) / 2
            if F.c[j] > hi[j] + v["buf"]:
                lvl = (lo[j] if v["stop"] == "opp" else mid) - v["sl_buf"]
                out.append((F.t[j + 1], 1, lvl, dnum[j]))
            elif F.c[j] < lo[j] - v["buf"]:
                lvl = (hi[j] if v["stop"] == "opp" else mid) + v["sl_buf"]
                out.append((F.t[j + 1], -1, lvl, dnum[j]))
        if not out:
            self.cache[key] = None
            return None
        tt = np.array([x[0].to_datetime64() for x in out])
        f = np.searchsorted(self.t, tt)
        ok = f < len(self.t)
        d = np.array([x[1] for x in out])[ok]
        lvl = np.array([x[2] for x in out])[ok]
        grp = np.array([x[3] for x in out])[ok]
        f = f[ok]
        entry = self.o[f] + np.where(d == 1, SPREAD, 0.0)
        sd = np.maximum(d * (entry - lvl), MIN_STOP)
        self.cache[key] = (f, d, sd, grp)
        return self.cache[key]


def b_trades(B, v, spread=None):
    global SPREAD
    old = SPREAD
    if spread is not None:
        SPREAD = spread
    try:
        cand = B.candidates(v)
        if cand is None:
            return pd.DataFrame(columns=["t", "d", "R"])
        f, d, sd, grp = cand
        if v["side"] == 1:
            m = d == 1
            f, d, sd, grp = f[m], d[m], sd[m], grp[m]
        if spread is not None:                         # стоп считается от цены входа с другим спредом
            entry_old = B.o[f] + np.where(d == 1, old, 0.0)
            lvl = entry_old - d * sd
            entry = B.o[f] + np.where(d == 1, SPREAD, 0.0)
            sd = np.maximum(d * (entry - lvl), MIN_STOP)
        Nbars, tp, trail, special = parse_exit(v["exit"], 60)
        t = B.t
        if special == "close20":
            t0 = t[f]
            day0 = t0.astype("datetime64[D]")
            c = day0 + np.timedelta64(20, "h")
            c = np.where(c <= t0, c + np.timedelta64(1, "D"), c)
            last_abs = np.searchsorted(t, c) - 1
        else:
            hold = Nbars if Nbars is not None else 120 * 60
            last_abs = np.searchsorted(t, t[f] + np.timedelta64(int(hold), "m")) - 1
        last_abs = np.minimum(last_abs, len(t) - 1)
        last = np.maximum(last_abs - f, 0)
        res_r, res_k = np.zeros(len(f)), np.zeros(len(f), int)
        for a in range(0, len(f), 200):
            sl = slice(a, a + 200)
            W = int(last[sl].max()) + 1
            win = Windows(t, B.o, B.h, B.l, B.c, B.nights, f[sl], d[sl], W)
            r, kk = win.run(sd[sl], last[sl], tp, trail)
            res_r[sl], res_k[sl] = r, kk
        sel = one_position(f, f + res_k, grp)
        return pd.DataFrame({"t": pd.DatetimeIndex(t[f[sel]]), "d": d[sel], "R": res_r[sel]})
    finally:
        SPREAD = old


# ── оценка ────────────────────────────────────────────────────────────

def monthly(df, months):
    if not len(df):
        return np.zeros(len(months))
    s = df.groupby(pd.DatetimeIndex(df["t"]).to_period("M"))["R"].sum()
    return s.reindex(months, fill_value=0.0).to_numpy()


def stats(df, periods):
    r = df["R"].to_numpy(float)
    out = {"n": len(r), "R": r.mean() if len(r) else np.nan, "total": r.sum()}
    gl = -r[r < 0].sum()
    out["PF"] = r[r > 0].sum() / gl if gl > 0 else np.inf
    eq = np.cumsum(r)
    out["dd"] = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])) if len(r) else 0.0
    t = pd.DatetimeIndex(df["t"])
    for lab, a, b in periods:
        g = r[(t >= a) & (t < b)]
        out[f"tot_{lab}"] = g.sum(); out[f"n_{lab}"] = len(g)
    return out


def stationary_idx(T, rng, mean_block=3.0):
    p = 1.0 / mean_block
    idx = np.empty(T, int)
    idx[0] = rng.integers(T)
    for k in range(1, T):
        idx[k] = rng.integers(T) if rng.random() < p else (idx[k - 1] + 1) % T
    return idx


def reality_check(diff):
    """diff — (вариант × месяц) разность с базой. Возврат: t, p_RC (максимум t по сетке, стационарный бутстрэп)."""
    rng = np.random.default_rng(SEED)
    V, T = diff.shape
    mu = diff.mean(axis=1)
    cen = diff - mu[:, None]
    bm = np.empty((V, BOOT))
    for b in range(BOOT):
        bm[:, b] = cen[:, stationary_idx(T, rng)].mean(axis=1)
    se = bm.std(axis=1)
    live = se > 1e-12
    t = np.where(live, mu / np.where(live, se, 1), 0.0)
    tstar = np.where(live[:, None], bm / np.where(live, se, 1)[:, None], -np.inf)
    tmax = tstar.max(axis=0)
    p = np.array([(tmax >= x).mean() if l else 1.0 for x, l in zip(t, live)])
    return t, p


# ── отчёт по критериям предрегистрации ────────────────────────────────

A_NUM = {"mult": A_STOPS, "exit_time": ["x6", "x12", "x24", "x48", "x96"], "exit_tp": ["tp2", "tp3", "tp5"]}
B_NUM = {"exit_tp": ["tp2", "tp3", "tp4", "tp5", "tp7", "tp10"]}
A_CAT = {"side": [1, 0], "d1": ["struct", "ema", "off"]}
B_CAT = {"stop": ["opp", "mid"], "side": [0, 1]}


def neighbours(bot, rec, by_key, base_key):
    """Соседи варианта (без самой базы): этап 1 — отличие по одной оси (числовой — соседнее значение,
    категориальной — любое другое; выход — соседний в своём семействе), этап 2 — соседние значения в списке."""
    v, stage = rec["v"], rec["stage"]
    out = []
    if stage == "s1":
        num = A_NUM if bot == "A" else B_NUM
        cat = A_CAT if bot == "A" else B_CAT
        if bot == "A":
            k = A_STOPS.index(v["mult"])
            for j in (k - 1, k + 1):
                if 0 <= j < len(A_STOPS):
                    out.append(dict(v, mult=A_STOPS[j]))
        for fam in ("exit_time", "exit_tp"):
            lst = num.get(fam)
            if lst and v["exit"] in lst:
                k = lst.index(v["exit"])
                for j in (k - 1, k + 1):
                    if 0 <= j < len(lst):
                        out.append(dict(v, exit=lst[j]))
        for ax, vals in cat.items():
            for x in vals:
                if x != v[ax]:
                    out.append(dict(v, **{ax: x}))
    else:
        ax = stage.split(":")[1]
        lst = (A_STAGE2 if bot == "A" else B_STAGE2)[ax]
        k = lst.index(v[ax])
        for j in (k - 1, k + 1):
            if 0 <= j < len(lst):
                out.append(dict(v, **{ax: lst[j]}))
    recs = [by_key.get(vkey(x)) for x in out if vkey(x) != base_key]
    return [r for r in recs if r is not None]


def label(bot, v):
    base = A_BASE if bot == "A" else B_BASE
    diff = [f"{k}={v[k]}" for k in v if v[k] != base[k]]
    return ", ".join(diff) if diff else "база"


def walk_forward(recs, base, months, train_m, test_m, first):
    """Скользящий выбор лучшего варианта этапа 1 по сумме R на окне подбора → следующее окно проверки."""
    per = pd.PeriodIndex(months)
    s1 = [r for r in recs if r["stage"] == "s1"]
    M = np.array([r["m"] for r in s1])
    wf, fx, picks = 0.0, 0.0, []
    start = pd.Period(first, "M")
    while start <= per[-1]:
        tr = (per >= start - train_m) & (per < start)
        te = (per >= start) & (per < start + test_m)
        k = int(np.argmax(M[:, tr].sum(axis=1)))
        wf += M[k, te].sum(); fx += base["m"][te].sum()
        picks.append(k)
        start = start + test_m
    return wf, fx, len(set(picks)), len(picks)


def report(args):
    D = pickle.load(open(args.res, "rb"))
    bot, months, recs = D["bot"], D["months"], D["res"]
    periods = A_PERIODS if bot == "A" else B_PERIODS
    need = 4 if bot == "A" else 3
    base = recs[0]
    base_key = vkey(base["v"])
    by_key = {vkey(r["v"]): r for r in recs[1:]}
    rest = [r for r in recs[1:] if vkey(r["v"]) != base_key]
    diff = np.array([r["m"] - base["m"] for r in rest])
    t, p = reality_check(diff)
    bs = base["st"]
    print(f"# {bot}: вариантов {len(rest)}, база: n={bs['n']} R={bs['R']:+.3f} итог {bs['total']:+.1f}R "
          f"PF {bs['PF']:.2f} просадка {bs['dd']:.1f}R | " + " ".join(f"{lab} {bs['tot_' + lab]:+.1f}"
                                                                    for lab, _, _ in periods))
    rows = []
    for r, tv, pv in zip(rest, t, p):
        st = r["st"]
        better = sum(st[f"tot_{lab}"] > bs[f"tot_{lab}"] for lab, _, _ in periods)
        nb = neighbours(bot, r, by_key, base_key)
        nb_ok = [x["st"]["total"] > bs["total"] for x in nb]
        if r["stage"] == "s1":
            plateau = len(nb) >= 2 and np.mean(nb_ok) >= 0.75
        else:
            plateau = len(nb) >= 1 and all(nb_ok)
        dd_ok = st["dd"] <= 1.25 * bs["dd"]
        c = dict(rc=pv <= 0.05, per=better >= need, plat=plateau, dd=dd_ok)
        rows.append(dict(r=r, t=tv, p=pv, better=better, nb=f"{sum(nb_ok)}/{len(nb)}", c=c,
                         ok=all(c.values())))
    rows.sort(key=lambda x: -x["t"])
    print(f"\nПо критериям 1–4 прошли: {sum(x['ok'] for x in rows)}")
    print("\n| Вариант (отличие от базы) | Этап | Сделок | R | Итог R | Просадка | t | p_RC | Лучше базы по периодам | Соседи лучше | Итог |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    for x in rows[:args.top]:
        st = x["r"]["st"]
        flags = "".join("✓" if x["c"][k] else "✗" for k in ("rc", "per", "plat", "dd"))
        print(f"| {label(bot, x['r']['v'])} | {x['r']['stage']} | {st['n']} | {st['R']:+.3f} | {st['total']:+.1f} | "
              f"{st['dd']:.1f} | {x['t']:+.2f} | {x['p']:.3f} | {x['better']}/{len(periods)} | {x['nb']} | {flags} |")
    if bot == "A":
        wf, fx, nd, nw = walk_forward(recs, base, months, 24, 6, "2019-01")
    else:
        wf, fx, nd, nw = walk_forward(recs, base, months, 12, 3, "2024-01")
    print(f"\nWalk-forward (этап 1, выбор лучшего по сумме R): склейка {wf:+.1f}R против базы {fx:+.1f}R "
          f"на тех же окнах; разных выборов {nd} из {nw} окон")
    ok = [x for x in rows if x["ok"]]
    if ok and (args.h1 or args.m1):
        print("\nКритерии 5–6 для прошедших 1–4 (спред 0.40 USD; для A — минутное исполнение 2023 — 2026-10-15):")
        if bot == "A":
            m1 = load_m1(args.m1) if args.m1 else None
            A = AData(S.load_m5(args.h1)[["open", "high", "low", "close"]], fine_m1=m1)
            fn = lambda v, sp=None: a_trades(A, v, sp)
            fb = a_trades_fine(A, base["v"])["R"].sum() if m1 is not None else np.nan
        else:
            B = BData(load_m1(args.m1))
            fn = lambda v, sp=None: b_trades(B, v, sp)
        sb = fn(base["v"], 0.40)["R"].sum()
        for x in ok:
            v = x["r"]["v"]
            sv = fn(v, 0.40)["R"].sum()
            line = f"- {label(bot, v)}: спред 0.40 — {sv:+.1f}R против базы {sb:+.1f}R"
            x["c"]["stress"] = sv > sb
            if bot == "A":
                fv = a_trades_fine(A, v)["R"].sum() if m1 is not None else np.nan
                line += f"; минутки — {fv:+.1f}R против базы {fb:+.1f}R"
                x["c"]["fine"] = fv > fb
            x["ok"] = all(x["c"].values())
            print(line + (" → ПРИНЯТЬ" if x["ok"] else " → не принят"))
    pickle.dump(rows, open(args.res + ".rows", "wb"))


# ── запуск ────────────────────────────────────────────────────────────

def load_m1(path):
    d = pd.read_csv(path, usecols=["time", "open", "high", "low", "close"])
    d["time"] = pd.to_datetime(d["time"], format="%Y.%m.%d %H:%M")
    d = d[d["time"] < CUT].set_index("time").sort_index()
    return d[~d.index.duplicated()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1")
    ap.add_argument("--m1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bot", choices=["A", "B"], required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--only-base", action="store_true")
    rp = sub.add_parser("report")
    rp.add_argument("--res", required=True)
    rp.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    if args.cmd == "report":
        report(args)
        return
    if args.bot == "A":
        A = AData(S.load_m5(args.h1)[["open", "high", "low", "close"]])
        variants = [("base", dict(A_BASE))] + ([] if args.only_base else a_variants())
        fn, periods, data = (lambda v, sp=None: a_trades(A, v, sp)), A_PERIODS, A
        lo = "2017-01-01"
    else:
        B = BData(load_m1(args.m1))
        variants = [("base", dict(B_BASE))] + ([] if args.only_base else b_variants())
        fn, periods, data = (lambda v, sp=None: b_trades(B, v, sp)), B_PERIODS, B
        lo = "2023-01-01"
    months = pd.period_range(lo, "2026-10", freq="M")
    res, seen = [], set()
    for k, (stage, v) in enumerate(variants):
        key = vkey(v)
        if key in seen and stage != "base":
            continue
        seen.add(key)
        df = fn(v)
        df = df[pd.DatetimeIndex(df["t"]) >= lo]          # 2014–2016 у H1 — только прогрев
        st = stats(df, periods)
        res.append(dict(stage=stage, v=v, st=st, m=monthly(df, months)))
        if k % 25 == 0 or args.only_base:
            print(f"{k}/{len(variants)} {stage} {v.get('exit')} n={st['n']} R={st['R']:+.3f} tot={st['total']:+.1f}",
                  flush=True)
    pickle.dump(dict(bot=args.bot, months=months, res=res), open(args.out, "wb"))


if __name__ == "__main__":
    main()
