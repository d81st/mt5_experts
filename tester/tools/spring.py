"""К3: «сжатая пружина» в сторону дня — docs/prereg/2026-12-20-k3-spring.md.

    python3 tester/tools/spring.py --h1 bars_XAUUSDm_H1.csv --count     # только число сигналов
    python3 tester/tools/spring.py --h1 bars_XAUUSDm_H1.csv             # прогон по предрегистрации
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import screen as S  # noqa: E402
from stretch_index import stretch  # noqa: E402
from structure import htf_on  # noqa: E402

COMP = 0.7
MIN_RUN = 3
WAIT = 24
IR_MAX = 0.5
NRAND = 2000
SEED = 20261220
IC_SPREAD = 0.12
PERIODS = [("2017–18", "2017-01-01", "2019-01-01"), ("2019–20", "2019-01-01", "2021-01-01"),
           ("2021–22", "2021-01-01", "2023-01-01"), ("2023–24", "2023-01-01", "2025-01-01"),
           ("2025–26", "2025-01-01", "2026-10-16")]
ALCH_RT = 127.2 / 11.8


def signals(F, d1, IR):
    """Список (j, d, box_hi, box_lo): сигнал на закрытии свечи j, вход на j+1."""
    atr = F.atr(14)
    ar = atr / pd.Series(atr).rolling(20).mean().to_numpy()
    comp = ar < COMP
    out, run, box, last_c = [], 0, None, -10 ** 9
    run_hi = run_lo = None
    for j in range(F.n):
        # пробой проверяем по коробке, построенной до j
        if box is not None and j - last_c <= WAIT:
            hi, lo = box
            side = 1 if F.c[j] > hi else (-1 if F.c[j] < lo else 0)
            if side:
                if d1[j] == side and np.isfinite(IR[side][j]) and IR[side][j] < IR_MAX:
                    out.append((j, side, hi, lo))
                box = None
                run = 0                                   # новая серия — только после пробоя
                continue
        elif box is not None:
            box = None
        if comp[j]:
            if run == 0:
                run_hi, run_lo = F.h[j], F.l[j]
            else:
                run_hi, run_lo = max(run_hi, F.h[j]), min(run_lo, F.l[j])
            run += 1
            if run >= MIN_RUN:
                box, last_c = (run_hi, run_lo), j
        else:
            run = 0
    return out


def trades(F, nights, sig, variant, spread):
    old = P.SPREAD
    P.SPREAD = spread
    try:
        j = np.array([s[0] for s in sig]); d = np.array([s[1] for s in sig])
        hi = np.array([s[2] for s in sig]); lo = np.array([s[3] for s in sig])
        f = j + 1
        atr = F.atr(14)[j]
        entry = F.o[np.minimum(f, F.n - 1)] + np.where(d == 1, spread, 0.0)
        if variant == "A":
            sd = np.maximum(3 * atr, P.MIN_STOP); N, tp = 24, None
        else:
            lvl = np.where(d == 1, lo - 0.2, hi + 0.2)
            sd = np.maximum(np.maximum(d * (entry - lvl), atr), P.MIN_STOP); N, tp = 120, 5.0
        ok = f + N - 1 < F.n
        f, d, sd = f[ok], d[ok], sd[ok]
        win = P.Windows(F.t, F.o, F.h, F.l, F.c, nights, f, d, N)
        r, kk = win.run(sd, np.full(len(f), N - 1), tp, None)
        sel = P.one_position(f, f + kk)
        return pd.DataFrame({"f": f[sel], "t": pd.DatetimeIndex(F.t[f[sel]]), "d": d[sel], "sd": sd[sel], "R": r[sel]}), N, tp
    finally:
        P.SPREAD = old


def random_p(F, nights, df, N, tp, rng):
    """Случайные входы: тот же месяц и час, та же сторона, стоп и выход."""
    t = pd.DatetimeIndex(F.t)
    key = (t.year * 100 + t.month) * 100 + t.hour
    valid = np.arange(F.n) + N - 1 < F.n
    pools = {}
    for k in np.unique(key):
        pools[k] = np.flatnonzero((key == k) & valid)
    tk = key[df["f"].to_numpy()]
    picks = np.stack([rng.choice(pools[k], NRAND) for k in tk], axis=1)       # NRAND × n
    d = np.tile(df["d"].to_numpy(), NRAND); sd = np.tile(df["sd"].to_numpy(), NRAND)
    f = picks.ravel()
    res = np.empty(len(f))
    for a in range(0, len(f), 20000):
        sl = slice(a, a + 20000)
        win = P.Windows(F.t, F.o, F.h, F.l, F.c, nights, f[sl], d[sl], N)
        res[sl], _ = win.run(sd[sl], np.full(len(f[sl]), N - 1), tp, None)
    means = res.reshape(NRAND, -1).mean(axis=1)
    real = df["R"].mean()
    return (np.sum(means >= real) + 1) / (NRAND + 1), float(np.median(means))


def summ(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0, R=np.nan, tot=0.0, dd=0.0)
    eq = np.r_[0, np.cumsum(x)]
    return dict(n=len(x), R=x.mean(), tot=x.sum(), dd=float(np.max(np.maximum.accumulate(eq) - eq)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", required=True)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--out", default="tester/results/k3-data/report.md")
    args = ap.parse_args()
    h1 = S.load_m5(args.h1)[["open", "high", "low", "close"]]
    A = P.AData(h1)
    F = A.F
    d1 = htf_on(F, A.D1, "1D", 5)
    IR = stretch(F)
    sig = [s for s in signals(F, d1, IR) if F.t[s[0]] >= pd.Timestamp("2017-01-01")]
    t = pd.DatetimeIndex([F.t[s[0]] for s in sig])
    print(f"сигналов 2017 — 2026-10: {len(sig)}; покупок {sum(s[1] == 1 for s in sig)}; по годам:",
          dict(pd.Series(t.year).value_counts().sort_index()))
    if args.count:
        return
    if len(sig) < 100:
        print("меньше 100 сигналов — прогон не делается (предрегистрация)")
        return
    rng = np.random.default_rng(SEED)
    out = ["# К3 — вывод инструмента spring.py", "", f"Сигналов 2017 — 2026-10: {len(sig)}.", ""]
    for variant in ("A", "B"):
        for sp, tag in [(0.25, "Exness 0.25"), (IC_SPREAD, "IC Markets 0.12")]:
            df, N, tp = trades(F, A.nights, sig, variant, sp)
            per = [summ(df[(df.t >= lo) & (df.t < hi)]["R"]) for _, lo, hi in PERIODS]
            allp = summ(df["R"])
            longs = summ(df[df.d == 1]["R"])
            rt = allp["tot"] / allp["dd"] if allp["dd"] > 0 else np.inf
            out.append(f"## Вариант {variant} ({tag})\n")
            out.append("| " + " | ".join(p[0] for p in PERIODS) + " | всё: R (сделок), итог, просадка, итог/просадка | только покупки |")
            out.append("|" + "---|" * (len(PERIODS) + 2))
            out.append("| " + " | ".join(f"{s['R']:+.3f} ({s['n']})" for s in per) +
                       f" | {allp['R']:+.3f} ({allp['n']}), {allp['tot']:+.1f}, {allp['dd']:.1f}, {rt:.2f} | "
                       f"{longs['R']:+.3f} ({longs['n']}), {longs['tot']:+.1f} |")
            yrs = df.groupby(df.t.dt.year)["R"].agg(["count", "mean"])
            out.append("\nПо годам: " + ", ".join(f"{y} {m:+.2f} ({int(c)})" for y, (c, m) in yrs.iterrows()))
            if sp == 0.25:
                p, med = random_p(F, A.nights, df, N, tp, rng)
                c1 = sum(1 for s in per if s["n"] and s["R"] > 0)
                ok = c1 >= 4 and p <= 0.025 and rt >= ALCH_RT
                out.append(f"\nКритерии: плюс в {c1} из 5 периодов (нужно 4) — {'да' if c1 >= 4 else 'нет'}; "
                           f"p случайных входов {p:.3f} (медиана R случайных {med:+.3f}) — {'да' if p <= 0.025 else 'нет'}; "
                           f"итог/просадка {rt:.2f} против {ALCH_RT:.2f} у Alchemist — {'да' if rt >= ALCH_RT else 'нет'}.")
                out.append(f"**Итог варианта {variant}: {'ПРИНЯТ' if ok else 'не принят'}.**\n")
            else:
                out.append("")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
