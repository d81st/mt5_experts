"""К5: утренний пробой по торговому дню (коробка 17:00–02:00 Нью-Йорка) — docs/prereg/2026-12-20-k5-trading-day-box.md.

    python3 tester/tools/trading_day_box.py --ex-h1 bars_XAUUSDm_H1.csv --ex-m1 bars_XAUUSDm_M1.csv \
        --b2-h1 b2/bars_XAUUSD_H1.csv --b2-m1 b2/bars_XAUUSD_M1.csv [--b2-m1-hist b2hist/bars_XAUUSD_M1.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import broker_compare as BC  # noqa: E402
import param_sweep as P  # noqa: E402

K5 = dict(P.B_BASE, asia_end=9, entry_end=13)
STD = dict(P.B_BASE)
SEED = 20261220
NBOOT = 5000
DEC_YEARS = list(range(2017, 2024))


def make_B(m1_utc, clock):
    df = m1_utc[["open", "high", "low", "close"]]
    if clock == "ny7":
        idx = df.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None) + pd.Timedelta("7h")
        df = df.set_axis(idx)
        df = df[~df.index.duplicated()].sort_index()
    B = P.BData.__new__(P.BData)
    B.m1 = df
    B.t = df.index.to_numpy()
    B.o, B.h, B.l, B.c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    B.nights = P.nights_of(df.index)
    B.cache = {}
    return B


def to_utc_index(t, clock):
    t = pd.DatetimeIndex(t)
    if clock == "utc":
        return t
    ny = t - pd.Timedelta("7h")
    return ny.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)


def trades(m1_utc, rule):
    clock = "ny7" if rule is K5 else "utc"
    df = P.b_trades(make_B(m1_utc, clock), rule)
    df["t"] = to_utc_index(df["t"], clock)
    return df.dropna(subset=["t"])


def coverage(m1_utc, year):
    days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
    have = pd.DatetimeIndex(m1_utc.index.normalize().unique())
    return np.isin(days, have).mean()


def summ(r):
    r = np.asarray(r, float)
    if not len(r):
        return dict(n=0, R=np.nan, tot=0.0, dd=0.0, rt=np.nan)
    eq = np.r_[0, np.cumsum(r)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return dict(n=len(r), R=r.mean(), tot=r.sum(), dd=dd, rt=r.sum() / dd if dd > 0 else np.inf)


def by_year(df, years):
    return {y: summ(df[df.t.dt.year == y]["R"]) for y in years}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ex-h1", required=True)
    ap.add_argument("--ex-m1", required=True)
    ap.add_argument("--b2-h1", required=True)
    ap.add_argument("--b2-m1", required=True)
    ap.add_argument("--b2-m1-hist", default=None)
    ap.add_argument("--out", default="tester/results/k5-data/report.md")
    args = ap.parse_args()
    exh, exm = BC.load(args.ex_h1), BC.load(args.ex_m1)
    exh, exm = exh[exh.index < P.CUT], exm[exm.index < P.CUT]
    b2h = BC.load(args.b2_h1)
    w = BC.weekly_offsets(exh[exh.index >= b2h.index[0] - pd.Timedelta("7D")], b2h)
    delta = pd.Series((w["k"] - w["rule"]).to_numpy(), index=w["week"])

    def offs(idx):
        wk = pd.DatetimeIndex(idx).to_period("W")
        return BC.rule_offset(idx) + delta.reindex(wk).fillna(0).to_numpy()

    parts = [BC.load(args.b2_m1)]
    if args.b2_m1_hist:
        parts.insert(0, BC.load(args.b2_m1_hist))
    b2m = pd.concat(parts)
    b2m = b2m[~b2m.index.duplicated()].sort_index()
    b2u = BC.to_utc(b2m, offs(b2m.index))

    out = ["# К5 — вывод инструмента trading_day_box.py", ""]
    cov = {y: coverage(b2u, y) for y in range(2016, 2027)}
    out.append("Покрытие торговых дней минутками IC Markets: " + ", ".join(f"{y} {c:.0%}" for y, c in cov.items()))
    ic_years = [y for y in range(2017, 2023) if cov[y] >= 0.9]
    full_hist = len(ic_years) >= 4
    out.append(f"Полных лет IC Markets 2017–2022: {ic_years} → решение по "
               f"{'2017–2023' if full_hist else '2023 (запасной вариант предрегистрации)'}.\n")

    ic = {name: trades(b2u, rule) for name, rule in (("К5", K5), ("обычная", STD))}
    ex = {name: trades(exm, rule) for name, rule in (("К5", K5), ("обычная", STD))}
    dec = {}
    for name in ("К5", "обычная"):
        a = ic[name][ic[name].t.dt.year.isin(ic_years)] if full_hist else ic[name].iloc[0:0]
        b = ex[name][ex[name].t.dt.year == 2023]
        dec[name] = pd.concat([a, b]).sort_values("t").reset_index(drop=True)
    years = (ic_years if full_hist else []) + [2023]

    out.append("## Решающий отрезок\n")
    out.append("| Правило | " + " | ".join(str(y) for y in years) + " | всё: R (сделок), итог, просадка, итог/просадка |")
    out.append("|---|" + "---|" * (len(years) + 1))
    st = {}
    for name in ("К5", "обычная"):
        yy = by_year(dec[name], years)
        s = summ(dec[name]["R"])
        st[name] = (yy, s)
        out.append(f"| {name} | " + " | ".join(f"{yy[y]['R']:+.3f} ({yy[y]['n']})" for y in years) +
                   f" | {s['R']:+.3f} ({s['n']}), {s['tot']:+.1f}, {s['dd']:.1f}, {s['rt']:.2f} |")
    months = pd.period_range(f"{years[0]}-01", f"{years[-1]}-12", freq="M")
    mk = P.monthly(dec["К5"], months)
    ms = P.monthly(dec["обычная"], months)
    if full_hist:
        keep = np.isin(months.year, years)
        mk, ms = mk[keep], ms[keep]
    diff = mk - ms
    rng = np.random.default_rng(SEED)
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(NBOOT)])
    obs = diff.mean()
    p = (np.sum(boot - obs >= obs) + 1) / (NBOOT + 1)
    yk, sk = st["К5"]; _, ss = st["обычная"]
    plus = sum(1 for y in years if yk[y]["n"] and yk[y]["R"] > 0)
    need = 5 if full_hist else 1
    c1, c2, c3, c4 = sk["R"] > ss["R"], sk["rt"] >= ss["rt"], plus >= need, p <= 0.05
    out.append("")
    out.append(f"Критерии: R {sk['R']:+.3f} против {ss['R']:+.3f} — {'да' if c1 else 'нет'}; итог/просадка {sk['rt']:.2f} "
               f"против {ss['rt']:.2f} — {'да' if c2 else 'нет'}; R > 0 в {plus} из {len(years)} лет (нужно {need}) — "
               f"{'да' if c3 else 'нет'}; p бутстрэпа месяцев {p:.3f} (разность {obs:+.2f}R в месяц) — {'да' if c4 else 'нет'}.")
    out.append(f"**Итог К5: {'ПРИНЯТ' if c1 and c2 and c3 and c4 else 'не принят'}.**\n")

    out.append("## Для описания (не для решения)\n")
    for src, d, yrs in (("IC Markets", ic, range(2017, 2027)), ("Exness", ex, range(2023, 2027))):
        for name in ("К5", "обычная"):
            yy = by_year(d[name], yrs)
            out.append(f"- {src}, {name}: " + ", ".join(f"{y} {v['R']:+.2f} ({v['n']})" for y, v in yy.items() if v["n"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
