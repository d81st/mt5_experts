"""К2: индекс растянутости (ИР) как фильтр к кандидатам — docs/prereg/2026-12-20-k2-stretch-index.md.

ИР на закрытой свече H1, в сторону сделки: среднее процентильных рангов (окно 501 свеча) четырёх показателей —
доля часовых изменений в сторону сделки из 24, отклонение от EMA50 в ATR14, VR(q=8, 240), ATR14 / SMA20(ATR14).
Фильтр: не открывать сделку при ИР ≥ порога (0.75; 0.70 и 0.80 — устойчивость). Движки — param_sweep.py.

    python3 tester/tools/stretch_index.py --h1 bars_XAUUSDm_H1.csv --m1 bars_XAUUSDm_M1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import screen as S  # noqa: E402
from science_filters import variance_ratio  # noqa: E402

THRS = [0.70, 0.75, 0.80]
MAIN = 0.75
NRAND = 2000
SEED = 20261220
IC_SPREAD = 0.12


def pct_rank(x, w=500):
    return pd.Series(x).rolling(w + 1, min_periods=w + 1).rank(pct=True).to_numpy()


def stretch(F):
    """ИР после закрытия каждой свечи F (Frame H1): {+1: массив, −1: массив}."""
    c = F.c
    ch = np.diff(c, prepend=np.nan)
    up = pd.Series((ch > 0).astype(float)).rolling(24).mean().to_numpy()
    dn = pd.Series((ch < 0).astype(float)).rolling(24).mean().to_numpy()
    atr = F.atr(14)
    ema = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    dev = (c - ema) / atr
    vr = variance_ratio(c, 240, 8)
    ar = atr / pd.Series(atr).rolling(20).mean().to_numpy()
    r3, r4 = pct_rank(vr), pct_rank(ar)
    return {1: (pct_rank(up) + pct_rank(dev) + r3 + r4) / 4,
            -1: (pct_rank(dn) + pct_rank(-dev) + r3 + r4) / 4}


# ── кандидаты сигналов с результатом (до отбора «одна позиция») ───────

def a_cands(A, v, spread):
    old = P.SPREAD
    P.SPREAD = spread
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
        atr = F.atr(v["atr_n"])
        sdv = v["mult"] * atr[np.maximum(i - 1, 0)]
        m &= np.isfinite(sdv)
        i, d, sdv = i[m], d[m], np.maximum(sdv[m], P.MIN_STOP)
        N, tp, trail, _ = P.parse_exit(v["exit"], 1)
        full = i + N - 1 < F.n
        i, d, sdv = i[full], d[full], sdv[full]
        win = P.Windows(F.t, F.o, F.h, F.l, F.c, A.nights, i, d, N)
        r, kk = win.run(sdv, np.full(len(i), N - 1), tp, trail)
        t = pd.DatetimeIndex(F.t[i])
        return dict(f=i, ie=i + kk, d=d, r=r, t=t, grp=None, h1=i - 1)
    finally:
        P.SPREAD = old


def b_cands(B, v, spread, h1_start):
    old = P.SPREAD
    try:
        f, d, sd, grp = B.candidates(v)            # кэш посчитан при спреде 0.25
        P.SPREAD = spread
        if spread != old:
            entry_old = B.o[f] + np.where(d == 1, old, 0.0)
            lvl = entry_old - d * sd
            entry = B.o[f] + np.where(d == 1, spread, 0.0)
            sd = np.maximum(d * (entry - lvl), P.MIN_STOP)
        Nbars, tp, trail, _ = P.parse_exit(v["exit"], 60)
        t = B.t
        hold = Nbars if Nbars is not None else 120 * 60
        last_abs = np.minimum(np.searchsorted(t, t[f] + np.timedelta64(int(hold), "m")) - 1, len(t) - 1)
        last = np.maximum(last_abs - f, 0)
        r, kk = np.zeros(len(f)), np.zeros(len(f), int)
        for a in range(0, len(f), 200):
            sl = slice(a, a + 200)
            win = P.Windows(t, B.o, B.h, B.l, B.c, B.nights, f[sl], d[sl], int(last[sl].max()) + 1)
            r[sl], kk[sl] = win.run(sd[sl], last[sl], tp, trail)
        te = pd.DatetimeIndex(t[f])
        h1 = np.searchsorted(h1_start, (te - pd.Timedelta("1h")).to_numpy(), side="right") - 1
        return dict(f=f, ie=f + kk, d=d, r=r, t=te, grp=grp, h1=h1)
    finally:
        P.SPREAD = old


def select(C, keep):
    idx = np.flatnonzero(keep)
    g = None if C["grp"] is None else C["grp"][idx]
    s = idx[P.one_position(C["f"][idx], C["ie"][idx], g)]
    return pd.DataFrame({"t": C["t"][s], "d": C["d"][s], "R": C["r"][s]})


def ir_of(C, IR):
    h = C["h1"]
    out = np.full(len(h), np.nan)
    ok = h >= 0
    for side in (1, -1):
        m = ok & (C["d"] == side)
        out[m] = IR[side][h[m]]
    return out


def summ(df, lo, hi):
    x = df[(df["t"] >= lo) & (df["t"] < hi)]["R"].to_numpy(float)
    if not len(x):
        return dict(n=0, R=np.nan, tot=0.0, dd=0.0, rt=np.nan)
    eq = np.r_[0, np.cumsum(x)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return dict(n=len(x), R=x.mean(), tot=x.sum(), dd=dd, rt=x.sum() / dd if dd > 0 else np.inf)


def fmt(s):
    return f"{s['R']:+.3f} ({s['n']})" if s["n"] else "— (0)"


def evaluate(name, C, irv, years, dec_lo, dec_hi, rng, out):
    base_keep = np.ones(len(C["r"]), bool)
    base = select(C, base_keep)
    in_dec = (C["t"] >= dec_lo) & (C["t"] < dec_hi)
    out.append(f"\n## {name}\n")
    out.append("| Вариант | " + " | ".join(str(y) for y, _, _ in years) + f" | {dec_lo[:4]}–{str(int(dec_hi[:4]) - 1)}: R, итог, просадка, итог/просадка |")
    out.append("|---|" + "---|" * (len(years) + 1))
    rows = {}
    for label, keep in [("база", base_keep)] + [(f"ИР < {t:.2f}", ~(irv >= t)) for t in THRS]:
        df = select(C, keep)
        ys = [summ(df, lo, hi) for _, lo, hi in years]
        sd = summ(df, dec_lo, dec_hi)
        rows[label] = (df, ys, sd, keep)
        out.append(f"| {label} | " + " | ".join(fmt(s) for s in ys) +
                   f" | {sd['R']:+.3f} ({sd['n']}), {sd['tot']:+.1f}, {sd['dd']:.1f}, {sd['rt']:.2f} |")
    # критерии
    _, bys, bsd, _ = rows["база"]
    dec_years = [k for k, (y, lo, hi) in enumerate(years) if lo >= dec_lo and hi <= dec_hi]
    res = {}
    for t in THRS:
        df, ys, sd, keep = rows[f"ИР < {t:.2f}"]
        better = sum(1 for k in dec_years if ys[k]["n"] and ys[k]["R"] > bys[k]["R"])
        res[t] = dict(gain=sd["R"] - bsd["R"], better=better, rt_ok=sd["rt"] >= bsd["rt"], keep=keep, sd=sd)
    m = res[MAIN]
    p_keep = m["keep"][in_dec].mean()
    cnt = 0
    for _ in range(NRAND):
        keep = rng.random(len(C["r"])) < p_keep
        keep |= ~in_dec
        s = summ(select(C, keep), dec_lo, dec_hi)
        cnt += s["R"] >= m["sd"]["R"]
    p = (cnt + 1) / (NRAND + 1)
    nb_ok = all(res[t]["gain"] >= 0.5 * m["gain"] for t in THRS if t != MAIN) and m["gain"] > 0
    need = len(dec_years) - 1 if len(dec_years) > 1 else 1
    c1 = m["better"] >= need
    passed = c1 and m["rt_ok"] and p <= 0.025 and nb_ok
    out.append("")
    out.append(f"Доля сигналов, которые фильтр 0.75 оставляет в {dec_lo[:4]}–{str(int(dec_hi[:4]) - 1)}: {p_keep:.2f}.")
    out.append(f"Критерии (порог 0.75): лучше базы в {m['better']} из {len(dec_years)} лет (нужно {need}) — "
               f"{'да' if c1 else 'нет'}; итог/просадка {m['sd']['rt']:.2f} против {bsd['rt']:.2f} — "
               f"{'да' if m['rt_ok'] else 'нет'}; p случайного отбрасывания {p:.3f} — {'да' if p <= 0.025 else 'нет'}; "
               f"соседи (прирост 0.70 / 0.80: {res[0.70]['gain']:+.3f} / {res[0.80]['gain']:+.3f} при "
               f"{m['gain']:+.3f}) — {'да' if nb_ok else 'нет'}.")
    out.append(f"**Итог {name.split(' (')[0]}: {'ПРИНЯТ' if passed else 'не принят'}.**")
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--out", default="tester/results/k2-data/report.md")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    h1 = S.load_m5(args.h1)[["open", "high", "low", "close"]]
    A = P.AData(h1)
    IR = stretch(A.F)
    out = ["# К2 — вывод инструмента stretch_index.py", ""]

    ya = [(str(y), f"{y}-01-01", f"{y + 1}-01-01") for y in range(2017, 2024)]
    ya += [("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", "2026-01-01"), ("2026", "2026-01-01", "2026-10-16")]
    for sp, tag in [(0.25, "Exness, спред 0.25"), (IC_SPREAD, "IC Markets, 0.05 + комиссия 0.07")]:
        C = a_cands(A, dict(P.A_BASE), sp)
        irv = ir_of(C, IR)
        evaluate(f"A — Alchemist long x24 ({tag})", C, irv, ya, "2017-01-01", "2023-01-01", rng, out)

    B = P.BData(P.load_m1(args.m1))
    yb = [("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"),
          ("2025", "2025-01-01", "2026-01-01"), ("2026", "2026-01-01", "2026-10-16")]
    for sp, tag in [(0.25, "Exness, спред 0.25"), (IC_SPREAD, "IC Markets, 0.05 + комиссия 0.07")]:
        C = b_cands(B, dict(P.B_BASE), sp, A.F.t.to_numpy())
        irv = ir_of(C, IR)
        evaluate(f"B — пробой Азии 5R ({tag})", C, irv, yb, "2023-01-01", "2024-01-01", rng, out)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
