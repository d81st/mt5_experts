"""Окна ICT для Alchemist на H1-истории 2017–2023 — предрегистрированная проверка
(`tester/results/alch-ict-windows.md`, коммит ac05d04). Исполнение и случайные входы — как в
`alch_h1_history.py` (часовые бары Exness, спред 0.25, стоп 3 ATR14, своп, одна позиция).
Окно — по часу Нью-Йорка бара входа, сигнал вне окна пропускается.

    python3 tester/tools/alch_windows_history.py --bars bars_XAUUSDm_H1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import alch_h1_history as H  # noqa: E402
import screen as S  # noqa: E402
from structure import htf_on  # noqa: E402

WIN = {"all": None, "sb": [(3, 4), (10, 11), (14, 15)], "ny": [(7, 10)]}
VARIANTS = [("A", "sb", 12, 0), ("B", "sb", 24, 1), ("C", "ny", 12, 0), ("D", "ny", 24, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    h1 = S.load_m5(args.bars)
    h1 = h1[h1.index < "2024-01-01"]                     # 2024+ уже в подборе, здесь не нужны
    F = S.Frame(h1[["open", "high", "low", "close"]], "H1")
    D1 = S.resample(h1, "1D")
    up, dn = S.h4_filter(h1, F)
    raw = S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20))
    d1 = htf_on(F, D1, "1D", 5)
    sig = [(i, d) for i, d in raw if d1[i - 1] == d]
    years = F.t.year.to_numpy()
    date = F.t.normalize().to_numpy()
    dow = F.t.dayofweek.to_numpy()
    ch = np.zeros(F.n)
    ch[1:] = np.where(date[1:] != date[:-1], np.where(dow[:-1] == 2, 3, 1), 0)
    nights = np.cumsum(ch)
    nyh = pd.DatetimeIndex(F.t).tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()
    rng = np.random.default_rng(args.seed)

    def inwin(i, w):
        return w is None or any(a <= nyh[i] < b for a, b in w)

    def run(w, N, side):
        s = [(i, d) for i, d in sig if i < F.n and inwin(i, w)]
        return pd.DataFrame(H.simulate(F, s, N, 3.0, 0.25, side, years, nights), columns=["i", "d", "R", "year"])

    def stats(df, N, lo, hi):
        g = df[(df.year >= lo) & (df.year <= hi)]
        if not len(g):
            return "нет сделок", None
        r = g.R.to_numpy()
        sims = H.baseline(F, list(g.itertuples(index=False, name=None)), N, 3.0, 0.25, years, nights, rng)
        gp, gl = r[r > 0].sum(), -r[r < 0].sum()
        eq = np.cumsum(r)
        dd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))
        pos = sum(g[g.year == y].R.sum() > 0 for y in range(lo, hi + 1))
        p = float((sims >= r.mean()).mean())
        return (f"n={len(g):4d} R={r.mean():+.3f} PF={gp / gl if gl else np.inf:.2f} итог {eq[-1]:+.1f}R "
                f"просадка {dd:.1f}R | прибыльных лет {pos}/{hi - lo + 1} | случайные {sims.mean():+.3f}, p={p:.3f}"), (r.mean(), p, pos)

    print("# Окна ICT для Alchemist H1, структура D1, стоп 3 ATR, спред 0.25; R на сделку\n")
    for lab, wname, N, side in VARIANTS:
        sd = "только покупки" if side else "обе стороны"
        print(f"## {lab}: окно {wname}, выход {N}, {sd}")
        base = run(None, N, side)
        win = run(WIN[wname], N, side)
        for nm, df in (("без окна", base), (f"окно {wname}", win)):
            yrs = " | ".join(f"{y}: {df[df.year == y].R.mean():+.2f} ({(df.year == y).sum()})" for y in range(2017, 2024))
            print(f"   {nm}: {yrs}")
        s_b, v_b = stats(base, N, 2017, 2022)
        s_w, v_w = stats(win, N, 2017, 2022)
        s_23, _ = stats(win, N, 2023, 2023)
        print(f"   2017–2022 без окна: {s_b}")
        print(f"   2017–2022 с окном : {s_w}")
        print(f"   2023 с окном      : {s_23}")
        ok = v_w and v_b and v_w[0] > v_b[0] and v_w[0] > 0 and v_w[1] <= 0.05 and v_w[2] >= 4
        print(f"   критерий предрегистрации: {'ВЫПОЛНЕН' if ok else 'не выполнен'}\n")

    print("## База (выход 12, обе стороны): средний R по часу NY входа, 2017–2022")
    df = run(None, 12, 0)
    df = df[(df.year >= 2017) & (df.year <= 2022)]
    df["h"] = nyh[df.i.to_numpy()]
    g = df.groupby("h").R.agg(["count", "mean"]).round(2)
    print(g.T.to_string())


if __name__ == "__main__":
    main()
