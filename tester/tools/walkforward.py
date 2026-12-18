"""Скользящий walk-forward для двух ботов предрегистрации (план 2026-11, п. 11): устойчив ли выбор настроек во
времени. Правила ботов и предрегистрацию не меняет — только диагностика. Данные строго до 2026-10-15.

Схема: на каждом окне подбора из небольшой сетки вариантов выбирается лучший (наибольший суммарный R, не меньше
20 сделок), и он торгует следующее окно проверки. Окна проверки склеиваются — это «честный» результат
подбора, который делался бы по ходу. Сравнение: замороженный вариант предрегистрации на тех же окнах.

A — Alchemist, часовые бары Exness 2017 — 2026-10-06 (движок `alch_h1_history.py`, грубое исполнение по H1):
    сетка — удержание 6 / 12 / 24 / 48 часов × обе стороны / только покупки × фильтр структуры D1 вкл. / выкл.
    (16 вариантов; сигнал, стоп 3 ATR, спред 0.25 USD — как в боте); подбор 24 месяца → проверка 6 месяцев,
    окна проверки 2019-H1 … 2026-H2 (до 2026-10-06). Замороженный вариант — long x24, структура D1.
    Эталон — случайные входы того же года, часа, направления, удержания и стопа (`alch_h1_history.baseline`).
B — пробой Азии, минутки 2023 — 2026-10-15 (движок `constructor.py`, сверен с MT5): сетка — все выходы
    конструктора для этого входа (тейк 3 / 5 / 10R, частичное, по времени 12 / 24 ч, трейлинги, закрытие в
    20:00) × обе стороны / только покупки (18 вариантов); подбор 12 месяцев → проверка 3 месяца, окна проверки
    2024-Q1 … 2026-Q4 (до 2026-10-15). Замороженный вариант — тейк 5R, обе стороны.

    python3 tester/tools/walkforward.py --h1 bars_XAUUSDm_H1.csv --m1 bars_XAUUSDm_M1.csv
"""
import argparse
import os
import sys
import types

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import alch_h1_history as AH  # noqa: E402
import constructor as C  # noqa: E402
import screen as S  # noqa: E402
from structure import htf_on  # noqa: E402

CUT = pd.Timestamp("2026-10-16")
MIN_TRAIN = 20


def windows(first, last, step_m, train_m):
    out = []
    s = pd.Timestamp(first)
    while s < pd.Timestamp(last):
        e = min(s + pd.DateOffset(months=step_m), pd.Timestamp(last))
        out.append((s - pd.DateOffset(months=train_m), s, e))
        s = s + pd.DateOffset(months=step_m)
    return out


def pick(var_trades, a, b):
    """Лучший вариант на окне подбора [a, b): наибольший суммарный R при ≥ MIN_TRAIN сделках."""
    best, best_sum = None, -np.inf
    for name, df in var_trades.items():
        g = df[(df.t >= a) & (df.t < b)]
        if len(g) >= MIN_TRAIN and g.R.sum() > best_sum:
            best, best_sum = name, g.R.sum()
    return best, best_sum


def summary(r):
    r = np.asarray(r, float)
    if not len(r):
        return dict(n=0)
    eq = np.cumsum(r)
    gl = -r[r < 0].sum()
    return dict(n=len(r), R=r.mean(), PF=r[r > 0].sum() / gl if gl > 0 else np.inf, total=eq[-1],
                dd=float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])))


def run_wf(var_trades, wins, fixed):
    rows, wf, fx = [], [], []
    for a, s, e in wins:
        name, tr_sum = pick(var_trades, a, s)
        if name is None:
            continue
        g = var_trades[name]
        g = g[(g.t >= s) & (g.t < e)]
        h = var_trades[fixed]
        h = h[(h.t >= s) & (h.t < e)]
        wf.append(g.assign(win=str(s.date()), var=name))
        fx.append(h.assign(win=str(s.date())))
        rows.append(dict(test=f"{s.date()} … {(e - pd.Timedelta(days=1)).date()}", chosen=name,
                         train_R=tr_sum, n=len(g), R_wf=g.R.mean() if len(g) else np.nan,
                         n_fixed=len(h), R_fixed=h.R.mean() if len(h) else np.nan))
    return pd.DataFrame(rows), pd.concat(wf), pd.concat(fx)


def part_a(path, rng):
    h1 = S.load_m5(path)
    h1 = h1[h1.index < CUT]
    F = S.Frame(h1[["open", "high", "low", "close"]], "H1")
    D1 = S.resample(h1, "1D")
    up, dn = S.h4_filter(h1, F)
    raw = S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20))
    d1 = htf_on(F, D1, "1D", 5)
    years = F.t.year.to_numpy()
    date = F.t.normalize().to_numpy()
    dow = F.t.dayofweek.to_numpy()
    ch = np.zeros(F.n)
    ch[1:] = np.where(date[1:] != date[:-1], np.where(dow[:-1] == 2, 3, 1), 0)
    nights = np.cumsum(ch)
    var = {}
    for N in (6, 12, 24, 48):
        for side in (0, 1):
            for use_d1 in (True, False):
                sig = [(i, d) for i, d in raw if (not use_d1) or d1[i - 1] == d]
                tr = AH.simulate(F, sig, N, 3.0, 0.25, side, years, nights)
                name = f"{'long' if side else 'both'} x{N}, D1 {'вкл' if use_d1 else 'выкл'}"
                df = pd.DataFrame(tr, columns=["i", "d", "R", "year"])
                df["t"] = F.t[df.i.to_numpy()]
                df["N"] = N
                var[name] = df
    fixed = "long x24, D1 вкл"
    wins = windows("2019-01-01", "2026-10-07", 6, 24)
    tab, wf, fx = run_wf(var, wins, fixed)

    def rand(df):
        tot, n = 0.0, 0
        for N, g in df.groupby("N"):
            tr = list(g[["i", "d", "R", "year"]].itertuples(index=False, name=None))
            tot = tot + AH.baseline(F, tr, int(N), 3.0, 0.25, years, nights, rng) * len(tr)
            n += len(tr)
        return tot / n
    sims_wf, sims_fx = rand(wf), rand(fx)
    return tab, wf, fx, sims_wf, sims_fx, var


def part_b(path):
    args = types.SimpleNamespace(bars=path)
    P, df, ctx = C.prepare(args)
    ent = C.build_entries(P, df, ["asia-brk-M15"])["asia-brk-M15"]
    t_all = pd.to_datetime(P.t)
    var = {}
    for ex in C.exits_of("asia-brk-M15"):
        tab = C.outcomes_for(P, ent, ex, "asia-brk-M15")
        for side in (0, 1):
            keep = (t_all[tab[:, 0].astype(int)] < CUT)
            if side:
                keep &= tab[:, 1] == 1
            sel = C.one_position(tab[:, 0].astype(int), tab[:, 4].astype(int), np.asarray(keep), tab[:, 5])
            t = tab[sel]
            var[f"{ex}, {'long' if side else 'both'}"] = pd.DataFrame(
                {"t": t_all[t[:, 0].astype(int)], "R": t[:, 3], "d": t[:, 1]})
    fixed = "tp5, both"
    wins = windows("2024-01-01", "2026-10-16", 3, 12)
    tab, wf, fx = run_wf(var, wins, fixed)
    return tab, wf, fx, var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 220, "display.max_rows", 100, "display.max_columns", 20)

    print("# A — Alchemist (H1 2017 — 2026-10-06), подбор 24 мес → проверка 6 мес\n")
    tab, wf, fx, sw, sf, var = part_a(args.h1, rng)
    print(tab.round(3).to_string(index=False))
    for lab, d, sims in (("walk-forward (склейка)", wf, sw), ("замороженный long x24, D1", fx, sf)):
        s = summary(d.R)
        print(f"{lab:28s} n={s['n']} R={s['R']:+.3f} PF={s['PF']:.2f} итог {s['total']:+.1f}R просадка {s['dd']:.1f}R "
              f"| случайные {sims.mean():+.3f}, p={float((sims >= s['R']).mean()):.3f}")
    print("по годам (WF / замороженный): " + " | ".join(
        f"{y}: {wf[wf.t.dt.year == y].R.mean():+.2f} / {fx[fx.t.dt.year == y].R.mean():+.2f}" for y in range(2019, 2027)))
    print("как часто выбирали:", tab.chosen.value_counts().to_dict())
    print("лучшие варианты за всё время 2019–2026 (задним числом):")
    allr = {k: v[v.t >= "2019-01-01"].R for k, v in var.items()}
    for k in sorted(allr, key=lambda k: -allr[k].sum())[:5]:
        s = summary(allr[k])
        print(f"   {k:22s} n={s['n']} R={s['R']:+.3f} итог {s['total']:+.1f}R")

    print("\n# B — пробой Азии (M1 2023 — 2026-10-15), подбор 12 мес → проверка 3 мес\n")
    tab, wf, fx, var = part_b(args.m1)
    print(tab.round(3).to_string(index=False))
    for lab, d in (("walk-forward (склейка)", wf), ("замороженный tp5, both", fx)):
        s = summary(d.R)
        print(f"{lab:28s} n={s['n']} R={s['R']:+.3f} PF={s['PF']:.2f} итог {s['total']:+.1f}R просадка {s['dd']:.1f}R")
    print("как часто выбирали:", tab.chosen.value_counts().to_dict())


if __name__ == "__main__":
    main()
