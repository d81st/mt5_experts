"""Идея 2 из docs/idea-ict-models.md: направление дня по свечам D1 (ICT) как фильтр Alchemist H1
вместо структуры D1 или вместе с ней (2026-12-15).

Направление дня i — по двум последним закрытым дням (i−1 и i−2), дни — по серверу (UTC+0):
  * закрытие вчера выше максимума позавчера, или снят минимум позавчера и закрытие выше него — покупки;
  * зеркально — продажи;
  * вчера вышли за обе стороны позавчерашней свечи и закрылись внутри — день пропускается.
Фильтры: off / struct (код бота) / ict / both (struct и ict совпадают).
Исполнение и оценка — движок конструктора (`constructor.py`), периоды 2024, 2025, январь–май 2026.

    python3 tester/tools/alch_d1bias.py --bars bars_XAUUSDm_M1.csv --out alch_d1bias.csv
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
from ict_sweep import d1_ict  # noqa: E402

FILTERS = ["off", "struct", "ict", "both"]
SIDES = ["both", "long"]
EXITS = ["time12h", "time24h"]


def ict_on_minutes(P, df):
    D1 = S.resample(df.set_index("time")[["open", "high", "low", "close"]], "1D")
    b = d1_ict(D1)
    k = np.searchsorted(D1.index.to_numpy(), P.t, side="right") - 1
    return np.where(k >= 0, b[np.clip(k, 0, None)], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    P, df, ctx = C.prepare(args)
    mk = C.Monkey(P, rng)
    cands = C.build_entries(P, df, ["alch-H1"])["alch-H1"]
    ict = ict_on_minutes(P, df)
    res, zs = [], []
    for ex in EXITS:
        tab = C.outcomes_for(P, cands, ex, "alch-H1")
        f = tab[:, 0].astype(int); d = tab[:, 1].astype(int)
        for flt, side in itertools.product(FILTERS, SIDES):
            keep = np.ones(len(tab), bool)
            if flt in ("ict", "both"):
                keep &= ict[f] == d
            if side == "long":
                keep &= d == 1
            d1f = "struct" if flt in ("struct", "both") else "off"
            r, z = C.evaluate(P, ctx, mk, tab[keep], f"alch-H1|{d1f}|all|off|off|{ex}")
            r["name"] = f"{flt}|{side}|{ex}"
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
    # согласие фильтров на минутах сигналов
    st = ctx["st"][np.array([c[0] for c in cands])]
    ic = ict[np.array([c[0] for c in cands])]
    print(f"доля дней без направления ICT на сигналах: {(ic == 0).mean():.2f}; совпадение со структурой "
          f"(где оба есть): {(st[(ic != 0) & (st != 0)] == ic[(ic != 0) & (st != 0)]).mean():.2f}")
    for r in res:
        print(C.line(r) + (f" p_max={r['p_max']:.3f}" if "p_max" in r and "p_max=" not in C.line(r) else ""))


if __name__ == "__main__":
    main()
