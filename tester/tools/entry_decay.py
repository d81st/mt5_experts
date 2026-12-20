"""К1: профиль затухания входа (ПЗ) и «точный вход, широкий риск» — docs/prereg/2026-12-20-k1-entry-decay.md.

    python3 tester/tools/entry_decay.py --m1 bars_XAUUSDm_M1.csv --h1 bars_XAUUSDm_H1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import constructor as C  # noqa: E402
import fvg_sim as FS  # noqa: E402
import ict_sweep as IS  # noqa: E402
import screen as S  # noqa: E402
import slab_model as SL  # noqa: E402

HORIZONS = [15, 60, 240, 720, 1440]
NRAND0 = 2000
NRAND1 = 1000
SEED = 20261220
YEARS = [2023, 2024, 2025, 2026]


def ny_hour(t):
    return pd.DatetimeIndex(t).tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()


def events_ict(P, m1, st):
    ss = IS.setups(P, m1, 15, ny_hour)
    ev = []
    for s in ss:
        if s["lv"] != "any" or s["win"] != "07-20":
            continue
        x = IS.simulate(P, s, "tp3")
        if x is None:
            continue
        f, d, px = x[0], x[1], x[2]
        if st[f] == d:
            ev.append((f, d, px))
    return ev


def events_slab(P, m1, st):
    SL.LIQ_L = 2
    zones = SL.Zones(m1)
    ss = SL.scan(m1, 1, zones)
    ev = []
    for s in ss:
        if not s["htf"]:
            continue
        x = SL.simulate(P, s, "fvg", "ext", "tp3")
        if x is None:
            continue
        f, d, px = x[0], x[1], x[2]
        if st[f] == d:
            ev.append((f, d, px))
    return ev


def one_per_day(P, ev):
    ev = sorted(set(ev), key=lambda e: e[0])
    out, used = [], set()
    for f, d, px in ev:
        day = P.t[f].astype("datetime64[D]")
        if day in used:
            continue
        used.add(day); out.append((f, d, px))
    return out


def fwd_index(P, f, h):
    return np.searchsorted(P.t, P.t[f] + np.timedelta64(h, "m")) - 1


def decay(P, ev, atr_at, rng, pools, key):
    f = np.array([e[0] for e in ev]); d = np.array([e[1] for e in ev]); px = np.array([e[2] for e in ev])
    ref = np.where(d == 1, px - C.SPREAD, px)
    a = atr_at(f)
    picks = np.stack([rng.choice(pools[k], NRAND0) for k in key[f]], axis=1)      # NRAND0 × n
    rows = []
    for h in HORIZONS:
        e = np.minimum(fwd_index(P, f, h), P.n - 1)
        sig = d * (P.c[e] - ref) / a
        g = picks.ravel()
        eg = np.minimum(fwd_index(P, g, h), P.n - 1)
        rnd = (np.tile(d, NRAND0) * (P.c[eg] - P.o[g]) / np.tile(a, NRAND0)).reshape(NRAND0, -1).mean(axis=1)
        p = (np.sum(rnd >= sig.mean()) + 1) / (NRAND0 + 1)
        rows.append((h, sig.mean(), rnd.mean(), p))
    return rows


def trade_run(P, ev, atr_at, rng, pools, key):
    rows, busy = [], -1
    for f, d, px in ev:                                  # ev уже по одной в день, по времени
        if f <= busy:
            continue
        sd = max(3 * atr_at(np.array([f]))[0], C.MIN_STOP)
        r, ie = C.exit_trade(P, f, d, px, sd, "time24h")
        rows.append((f, d, sd, r)); busy = ie
    df = pd.DataFrame(rows, columns=["f", "d", "sd", "R"])
    df["year"] = pd.DatetimeIndex(P.t[df.f]).year
    acc = np.zeros(NRAND1)
    for f, d, sd in zip(df.f, df.d, df.sd):
        g = rng.choice(pools[key[f]], NRAND1)
        for k, gg in enumerate(g):
            ent = P.o[gg] + (C.SPREAD if d == 1 else 0.0)
            acc[k] += C.exit_trade(P, gg, d, ent, sd, "time24h")[0]
    acc /= len(df)
    p = (np.sum(acc >= df.R.mean()) + 1) / (NRAND1 + 1)
    return df, p, float(acc.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", required=True)
    ap.add_argument("--h1", required=True)
    ap.add_argument("--out", default="tester/results/k1-data/report.md")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    P = FS.Path(args.m1, start="2023-01-01")
    if P.t.max() >= np.datetime64("2026-10-16"):
        raise SystemExit("в данных остался холдаут")
    m1 = P.df.set_index("time")[["open", "high", "low", "close"]]
    st, _, _ = C.day_series(P, P.df)
    H = S.Frame(S.load_m5(args.h1)[["open", "high", "low", "close"]], "H1")
    hatr, hstart = H.atr(14), H.t.to_numpy()

    def atr_at(f):
        k = np.searchsorted(hstart, P.t[f] - np.timedelta64(60, "m"), side="right") - 1
        return hatr[k]

    t = pd.DatetimeIndex(P.t)
    key = ((t.year * 100 + t.month) * 100 + t.hour).to_numpy()
    valid = np.arange(P.n) < np.searchsorted(P.t, P.t[-1] - np.timedelta64(1440, "m"))
    pools = {k: np.flatnonzero((key == k) & valid) for k in np.unique(key)}

    out = ["# К1 — вывод инструмента entry_decay.py", ""]
    for name, fn in [("ICT 1 (M15, any, 07–20)", events_ict), ("scalping_lab (M1, зона H1, fvg)", events_slab)]:
        ev = one_per_day(P, fn(P, m1, st))
        ev = [e for e in ev if valid[e[0]] and np.isfinite(atr_at(np.array([e[0]]))[0])]
        yrs = pd.Series(pd.DatetimeIndex(P.t[[e[0] for e in ev]]).year).value_counts().sort_index()
        out.append(f"## {name}\n\nВходов (первый за день, по D1): {len(ev)}; по годам: "
                   + ", ".join(f"{y} — {n}" for y, n in yrs.items()) + "\n")
        out.append("| Горизонт | Сигнал, ATR | Случайные, ATR | Разница | p |")
        out.append("|---|---|---|---|---|")
        rows = decay(P, ev, atr_at, rng, pools, key)
        for h, s, r, p in rows:
            lab = f"{h} мин" if h < 60 else f"{h // 60} ч"
            out.append(f"| {lab} | {s:+.3f} | {r:+.3f} | {s - r:+.3f} | {p:.3f} |")
        by = {h: (s, r, p) for h, s, r, p in rows}
        ok = all(by[h][0] > by[h][1] and by[h][2] <= 0.05 for h in (240, 1440))
        out.append(f"\n**Шаг 0: {'пройден' if ok else 'не пройден'}** (нужно p ≤ 0.05 и перевес на 4 ч и 24 ч).\n")
        if ok:
            df, p, rmean = trade_run(P, ev, atr_at, rng, pools, key)
            ys = df.groupby("year")["R"].agg(["count", "mean"])
            out.append("Торговый прогон (стоп 3 ATR H1, выход 24 ч): " + ", ".join(
                f"{y} {m:+.3f} ({int(c)})" for y, (c, m) in ys.iterrows()) +
                f"; всего {df.R.mean():+.3f} ({len(df)}), итог {df.R.sum():+.1f}R; случайные {rmean:+.3f}, p {p:.3f}.")
            plus = sum(1 for y in YEARS if y in ys.index and ys.loc[y, "mean"] > 0)
            acc = plus >= 3 and p <= 0.025
            out.append(f"**Итог: {'ПРИНЯТ' if acc else 'не принят'}** (плюс в {plus} из 4 лет, p {p:.3f}).\n")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
