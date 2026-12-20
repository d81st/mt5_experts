"""К4: риск между Alchemist long x24 и пробоем Азии 5R по режиму дня — docs/prereg/2026-12-20-k4-regime-risk.md.

    python3 tester/tools/regime_risk.py --h1 bars_XAUUSDm_H1.csv --m1 bars_XAUUSDm_M1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import screen as S  # noqa: E402

LO = pd.Timestamp("2023-01-01")
NSHIFT = 2000
SEED = 20261220
RISK = {True: (1.5, 0.5), False: (0.5, 1.5)}      # спокойно / бурно: (Alchemist, Азия), %


def curve_stats(pnl):
    eq = np.r_[0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return eq[-1], dd, eq[-1] / dd if dd > 0 else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--out", default="tester/results/k4-data/report.md")
    args = ap.parse_args()
    h1 = S.load_m5(args.h1)[["open", "high", "low", "close"]]
    A = P.AData(h1)
    ta = P.a_trades(A, dict(P.A_BASE)); ta["bot"] = "A"
    B = P.BData(P.load_m1(args.m1))
    tb = P.b_trades(B, dict(P.B_BASE)); tb["bot"] = "B"
    tr = pd.concat([ta, tb]); tr["t"] = pd.DatetimeIndex(tr["t"])
    tr = tr[tr.t >= LO].sort_values("t").reset_index(drop=True)

    D1 = A.D1
    pc = D1["close"].shift(1)
    trr = np.maximum(D1["high"] - D1["low"], np.maximum((D1["high"] - pc).abs(), (D1["low"] - pc).abs()))
    atr = trr.rolling(14).mean()
    med = atr.shift(1).rolling(100).median()
    calm = (atr < med).to_numpy()
    valid = (atr.notna() & med.notna()).to_numpy()
    close_t = (D1.index + pd.Timedelta("1D")).to_numpy()
    k = np.searchsorted(close_t, tr.t.to_numpy(), side="right") - 1      # последний закрытый день
    assert (k >= 0).all() and valid[k].all()

    isA = (tr.bot == "A").to_numpy()
    R = tr.R.to_numpy(float)
    year = tr.t.dt.year.to_numpy()

    def pnl_for(calm_arr):
        c = calm_arr[k]
        wa = np.where(c, RISK[True][0], RISK[False][0])
        wb = np.where(c, RISK[True][1], RISK[False][1])
        return R * np.where(isA, wa, wb)

    base = R * 1.0
    sw = pnl_for(calm)
    tb_, db_, rb = curve_stats(base)
    ts_, ds_, rs = curve_stats(sw)
    out = ["# К4 — вывод инструмента regime_risk.py", "",
           f"Сделок 2023 — 2026-10: Alchemist {isA.sum()}, пробой Азии {(~isA).sum()}; доля дней «спокойно» "
           f"среди дней входа {calm[k].mean():.2f}.", ""]
    for bot in ("A", "B"):
        m = tr.bot == bot
        cm = calm[k][m.to_numpy()]
        rr = R[m.to_numpy()]
        out.append(f"- {'Alchemist' if bot == 'A' else 'Пробой Азии'}: спокойно {rr[cm].mean():+.3f}R ({cm.sum()}), "
                   f"бурно {rr[~cm].mean():+.3f}R ({(~cm).sum()})")
    out += ["", "| | Итог, % | Просадка, % | Итог / просадка | " + " | ".join(str(y) for y in range(2023, 2027)) + " |",
            "|---|---|---|---|" + "---|" * 4]
    yb = [base[year == y].sum() for y in range(2023, 2027)]
    ys = [sw[year == y].sum() for y in range(2023, 2027)]
    out.append(f"| по 1 % | {tb_:+.1f} | {db_:.1f} | {rb:.2f} | " + " | ".join(f"{v:+.1f}" for v in yb) + " |")
    out.append(f"| переключение | {ts_:+.1f} | {ds_:.1f} | {rs:.2f} | " + " | ".join(f"{v:+.1f}" for v in ys) + " |")

    rng = np.random.default_rng(SEED)
    n = len(calm)
    cnt = 0
    for _ in range(NSHIFT):
        s = int(rng.integers(1, n - 1))
        cnt += curve_stats(pnl_for(np.roll(calm, s)))[2] >= rs
    p = (cnt + 1) / (NSHIFT + 1)
    better_y = sum(1 for a, b in zip(ys, yb) if a > b)
    c1, c2, c3 = rs > rb, better_y >= 3, p <= 0.05
    out.append("")
    out.append(f"Критерии: итог/просадка {rs:.2f} против {rb:.2f} — {'да' if c1 else 'нет'}; лучше базы в {better_y} "
               f"годах из 4 — {'да' if c2 else 'нет'}; p циклических сдвигов {p:.3f} — {'да' if c3 else 'нет'}.")
    out.append(f"**Итог К4: {'ПРИНЯТ' if c1 and c2 and c3 else 'не принят'}.**")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
