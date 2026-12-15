"""Идея 5 из docs/idea-ict-models.md: отбор FVG по правилам ICT (2026-12-15).

Бычий FVG на баре k: low[k] > high[k−2] (медвежий — зеркально). Лимитка на 50 % разрыва, живёт 20 баров,
снимается, если цена раньше дошла до стопа. Стоп — за свечой k−2 (low[k−2] − 0.2 USD, не ближе 1 USD),
тейк 2R или 3R. Отбор (каждое правило отдельно и все вместе):
  c3  — третья свеча не закрылась за второй: close[k] ≤ high[k−1] (для медвежьего ≥ low[k−1]);
  swp — перед разрывом снята ликвидность: минимум баров k−4…k−2 ниже минимума 20 баров до них;
  htf — между входом и целью 3R нет незакрытого встречного FVG H4;
  all — все три.
Фильтр направления дня — off / структура D1. Таймфреймы M15 и H1. Исполнение лимитки — по минуткам,
результат и случайные входы — движок конструктора; периоды 2024, 2025, январь–май 2026.

    python3 tester/tools/ict_fvg_select.py --bars bars_XAUUSDm_M1.csv --out ict_fvg_select.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import constructor as C  # noqa: E402
import screen as S  # noqa: E402

TFS = {"M15": "15min", "H1": "60min"}
RULES = ["none", "c3", "swp", "htf", "all"]
D1F = ["off", "struct"]
EXITS = ["tp2", "tp3"]
LIFE = 20


def h4_fvgs(m1):
    """Незакрытые FVG H4: список (время появления, низ, верх, направление, время закрытия)."""
    H = S.resample(m1, "4h")
    h, l, c, t = H["high"].to_numpy(), H["low"].to_numpy(), H["close"].to_numpy(), H.index
    out = []
    for k in range(2, len(H)):
        for d, lo, hi in ((1, h[k - 2], l[k]), (-1, h[k], l[k - 2])):
            if hi <= lo:
                continue
            # закрыт, когда цена прошла разрыв насквозь; до закрытия того бара H4 считается живым
            end = None
            for j in range(k + 1, min(k + 400, len(H))):
                if (d == 1 and l[j] <= lo) or (d == -1 and h[j] >= hi):
                    end = t[j] + pd.Timedelta("4h"); break   # закрытие бара, где разрыв прошли (без заглядывания)
            out.append((t[k] + pd.Timedelta("4h"), lo, hi, d, end if end is not None else t[-1] + pd.Timedelta("4h")))
    return pd.DataFrame(out, columns=["born", "lo", "hi", "d", "dead"])


def setups(P, F, H4):
    h, l, o, c = F.h, F.l, F.o, F.c
    step = F.t[1] - F.t[0]
    born = H4["born"].to_numpy(); dead = H4["dead"].to_numpy()
    out = []
    for k in range(25, F.n - 1):
        for d in (1, -1):
            if d == 1 and not l[k] > h[k - 2]:
                continue
            if d == -1 and not h[k] < l[k - 2]:
                continue
            lo, hi = (h[k - 2], l[k]) if d == 1 else (h[k], l[k - 2])
            ce = (lo + hi) / 2
            sl = l[k - 2] - 0.2 if d == 1 else h[k - 2] + 0.2
            c3 = c[k] <= h[k - 1] if d == 1 else c[k] >= l[k - 1]
            swp = (l[k - 4:k - 1].min() < l[k - 24:k - 4].min()) if d == 1 else (h[k - 4:k - 1].max() > h[k - 24:k - 4].max())
            out.append(dict(k=k, d=d, ce=ce, sl=sl, c3=bool(c3), swp=bool(swp),
                            place=F.t[k] + step, until=F.t[min(k + LIFE, F.n - 1)] + step))
    return out


def fill(P, s):
    d = s["d"]
    f0 = int(np.searchsorted(P.t, s["place"].to_datetime64()))
    f1 = int(np.searchsorted(P.t, s["until"].to_datetime64()))
    if f0 >= f1:
        return None
    hh, ll = P.h[f0:f1], P.l[f0:f1]
    fl = (ll + C.SPREAD <= s["ce"]) if d == 1 else (hh >= s["ce"])
    dd = (ll <= s["sl"]) if d == 1 else (hh + C.SPREAD >= s["sl"])
    kf = int(np.argmax(fl)) if fl.any() else -1
    kd = int(np.argmax(dd)) if dd.any() else -1
    if kf < 0 or (kd >= 0 and kd < kf):
        return None
    f = f0 + kf
    entry = min(s["ce"], P.o[f] + C.SPREAD) if d == 1 else max(s["ce"], P.o[f])
    sd = max(d * (entry - s["sl"]), C.MIN_STOP)
    return f, d, entry, sd


def htf_clear(P, H4, f, d, entry, sd, R=3.0):
    """Нет живого встречного FVG H4, чья ближняя граница между входом и целью R."""
    t = P.t[f]
    alive = H4[(H4["born"].to_numpy() <= t) & (H4["dead"].to_numpy() > t) & (H4["d"].to_numpy() == -d)]
    if not len(alive):
        return True
    tgt = entry + d * R * sd
    edge = alive["lo"].to_numpy() if d == 1 else alive["hi"].to_numpy()
    between = (edge > entry) & (edge < tgt) if d == 1 else (edge < entry) & (edge > tgt)
    return not between.any()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    P, df, ctx = C.prepare(args)
    mk = C.Monkey(P, rng)
    m1 = df.set_index("time")[["open", "high", "low", "close"]]
    H4 = h4_fvgs(m1)
    res, zs = [], []
    for tf, rule in TFS.items():
        F = S.Frame(S.resample(m1, rule), tf)
        ss = setups(P, F, H4)
        rows, flags = [], []
        ss.sort(key=lambda s: s["place"])
        for s in ss:
            x = fill(P, s)
            if x is None:
                continue
            rows.append(x + (-1,))
            flags.append((s["c3"], s["swp"], htf_clear(P, H4, *x)))
        flags = np.array(flags, bool)
        print(f"# {tf}: разрывов {len(ss)}, исполнено {len(rows)}; c3 {flags[:, 0].mean():.2f}, "
              f"swp {flags[:, 1].mean():.2f}, htf {flags[:, 2].mean():.2f}", flush=True)
        masks = {"none": np.ones(len(rows), bool), "c3": flags[:, 0], "swp": flags[:, 1], "htf": flags[:, 2],
                 "all": flags.all(axis=1)}
        for ex in EXITS:
            tab = C.outcomes_for(P, rows, ex, "fvgsel")
            for rl, d1f in itertools.product(RULES, D1F):
                r, z = C.evaluate(P, ctx, mk, tab[masks[rl]], f"fvgsel|{d1f}|all|off|off|{ex}")
                r["name"] = f"{tf}|{rl}|{d1f}|{ex}"
                res.append(r)
                if z is not None:
                    zs.append(z)
                print(C.line(r), flush=True)
    zmax = np.nanmax(np.vstack(zs), axis=0)
    for r in res:
        if "z" in r and np.isfinite(r["z"]):
            r["p_max"] = float((zmax >= r["z"]).mean())
    out = pd.DataFrame(res)
    out["passed"] = [C.passed(r) for r in res]
    out.to_csv(args.out, index=False)
    print(f"\nсочетаний {len(res)}, прошли {int(out['passed'].sum())}; максимум z случайных: медиана "
          f"{np.median(zmax):.2f}, 90 % {np.quantile(zmax, 0.9):.2f}")
    for r in sorted([r for r in res if "z" in r and np.isfinite(r["z"])], key=lambda r: -r["z"]):
        print(C.line(r) + ("  ПРОШЛО" if C.passed(r) else ""))


if __name__ == "__main__":
    main()
