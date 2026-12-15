"""Окна времени ICT как фильтр для Alchemist H1 (идея 4 из docs/idea-ict-models.md, 2026-12-15).

База — Alchemist H1 со структурой D1 (код бота, `DayTrendFilter = 1`), стоп 3 × ATR14, выход по времени
12 или 24 часа; исполнение и оценка — движок конструктора (`constructor.py`: минутки, спред 0.25, своп,
случайные входы того же периода, часа, направления, стопа и выхода; поправка на перебор p_max по этой
сетке). Периоды подбора — 2024, 2025, январь–май 2026; июнь–октябрь 2026 не открывается.

Окна — по часу Нью-Йорка (летнее время учтено), сигнал берётся, если вход в окне:
  all  — без окна (база);
  lon  — лондонская килзона 02–05 NY;
  ny   — нью-йоркская килзона 07–10 NY;
  kz   — lon + ny;
  sb   — часы Silver Bullet 03–04, 10–11, 14–15 NY;
  day  — Лондон и утро Нью-Йорка подряд, 02–12 NY;
  out  — вне килзон (для сравнения).
Режим входа:
  skip  — сигнал вне окна пропускается;
  delay — вход переносится на начало следующего окна (не позже 24 ч), стоп в USD тот же,
          структура D1 проверяется на новой минуте входа.
TDO (открытие дня 00:00 NY): on — покупка только ниже цены открытия дня, продажа только выше.
Сторона: both / long.

    python3 tester/tools/alch_windows.py --bars bars_XAUUSDm_M1.csv --out alch_windows.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import constructor as C  # noqa: E402
import fvg_sim as FS  # noqa: E402

WINDOWS = {
    "all": None,
    "lon": [(2, 5)],
    "ny": [(7, 10)],
    "kz": [(2, 5), (7, 10)],
    "sb": [(3, 4), (10, 11), (14, 15)],
    "day": [(2, 12)],
    "out": "out",
}
MODES = ["skip", "delay"]
TDO = ["off", "on"]
SIDES = ["both", "long"]
EXITS = ["time12h", "time24h"]


def ny_clock(P):
    ny = pd.DatetimeIndex(P.t).tz_localize("UTC").tz_convert("America/New_York")
    hour = ny.hour.to_numpy()
    mid = ny.normalize().tz_convert("UTC").tz_localize(None).to_numpy()
    k = np.searchsorted(P.t, mid)                        # первая минута дня NY
    tdo = P.o[np.clip(k, 0, P.n - 1)]
    return hour, tdo


def in_window(hour, w):
    if w is None:
        return np.ones(len(hour), bool)
    if w == "out":
        return ~in_window(hour, WINDOWS["kz"])
    m = np.zeros(len(hour), bool)
    for a, b in w:
        m |= (hour >= a) & (hour < b)
    return m


def next_in(mask):
    """Индекс ближайшей минуты в окне начиная с текущей (n — нет)."""
    n = len(mask)
    out = np.full(n + 1, n)
    for i in range(n - 1, -1, -1):
        out[i] = i if mask[i] else out[i + 1]
    return out[:n]


def candidates(P, cands, win, mode, nxt):
    """Кандидаты (f, d, entry, sd, group) с учётом окна."""
    out = []
    lim = np.timedelta64(24 * 60, "m")
    for f, d, entry, sd, g in cands:
        if win[f]:
            out.append((f, d, entry, sd, g)); continue
        if mode == "skip":
            continue
        f2 = int(nxt[f])
        if f2 >= P.n or P.t[f2] - P.t[f] > lim:
            continue
        out.append((f2, d, P.o[f2] + (C.SPREAD if d == 1 else 0.0), sd, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    P, df, ctx = C.prepare(args)
    mk = C.Monkey(P, rng)
    base = C.build_entries(P, df, ["alch-H1"])["alch-H1"]
    hour, tdo = ny_clock(P)
    print(f"# alch-H1: кандидатов {len(base)}", flush=True)
    res, zs = [], []
    for wname, w in WINDOWS.items():
        win = in_window(hour, w)
        nxt = next_in(win)
        for mode in MODES:
            if (w is None or w == "out") and mode == "delay":
                continue
            cands = candidates(P, base, win, mode, nxt)
            for ex in EXITS:
                tab = C.outcomes_for(P, cands, ex, "alch-H1")
                f = tab[:, 0].astype(int); d = tab[:, 1].astype(int)
                px = P.o[f]
                for t_on, side in itertools.product(TDO, SIDES):
                    keep_extra = np.ones(len(tab), bool)
                    if t_on == "on":
                        keep_extra &= np.where(d == 1, px < tdo[f], px > tdo[f])
                    if side == "long":
                        keep_extra &= d == 1
                    name = f"alch-H1|struct|all|off|off|{ex}"
                    label = f"{wname}|{mode}|tdo-{t_on}|{side}|{ex}"
                    r, z = evaluate_extra(P, ctx, mk, tab, name, keep_extra)
                    r["name"] = label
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
    out.sort_values("z", ascending=False).to_csv(args.out, index=False)
    print(f"\nсочетаний {len(res)}, прошли {int(out['passed'].sum())}")
    print(f"максимум z случайных: медиана {np.median(zmax):.2f}, 90 % {np.quantile(zmax, 0.9):.2f}")
    for r in sorted([r for r in res if "z" in r and np.isfinite(r["z"])], key=lambda r: -r["z"])[:20]:
        print(C.line(r) + ("  ПРОШЛО" if C.passed(r) else ""))


def evaluate_extra(P, ctx, mk, tab, name, extra):
    """C.evaluate с дополнительной маской (окно уже учтено в tab)."""
    sub = tab[extra]
    if len(sub) == 0:
        return {"name": name, "n": 0}, None
    return C.evaluate(P, ctx, mk, sub, name)


if __name__ == "__main__":
    main()
