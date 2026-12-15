"""Идея 3 из docs/idea-ict-models.md: вход через IFVG после снятия равных экстремумов (2026-12-15).

Продажа (покупка — зеркально):
  1. равные максимумы — два подтверждённых пивота (L = 2) не дальше 50 баров друг от друга и не ближе
     3 баров, разница ≤ 0.1 × ATR14; уровень — больший из двух;
  2. снятие — бар, чей максимум выше уровня (не позже 50 баров после второго пивота);
  3. бычий FVG «на подходе»: последний разрыв low[k] > high[k−2] среди 20 баров до снятия включительно;
  4. инверсия — в течение 10 баров после снятия бар закрывается телом ниже нижней границы этого FVG
     (close < high[k−2] и open > close);
  5. вход по рынку на открытии следующего бара; стоп — над максимумом от снятия до инверсии + 0.2 USD
     (не ближе 1 USD); тейк 2R или 3R; одна позиция за раз.
Фильтры: направление дня (off / структура D1), окно (all / килзоны NY 02–05 и 07–10 по часу Нью-Йорка).
Исполнение и оценка — движок конструктора (`constructor.py`), периоды 2024, 2025, январь–май 2026.

    python3 tester/tools/ict_ifvg.py --bars bars_XAUUSDm_M1.csv --out ict_ifvg.csv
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

TFS = {"M5": "5min", "M15": "15min", "H1": "60min"}
D1F = ["off", "struct"]
WINS = ["all", "kz"]
EXITS = ["tp2", "tp3"]
L = 2


def pivots(x, sign):
    """Подтверждённые пивоты: индекс пивота c (известен на баре c + L)."""
    n = len(x)
    out = []
    for c in range(L, n - L):
        w = x[c - L:c + L + 1] * sign
        if w[L] == w.max() and w[L] > w[:L].max():
            out.append(c)
    return np.array(out, int)


def signals_side(F, d):
    """d = −1: равные максимумы → продажа; d = +1: равные минимумы → покупка.
    Возврат [(бар входа, направление, None, −1, цена стопа)]."""
    sgn = -d                                   # продажа ищет максимумы (sign +1)
    x = F.h if d == -1 else F.l
    atr = F.atr(14)
    pv = pivots(x, sgn)
    out, last_trig = [], -1
    for a_i in range(len(pv)):
        p2 = pv[a_i]
        for p1 in pv[max(0, a_i - 10):a_i][::-1]:
            if p2 - p1 < 3 or p2 - p1 > 50:
                continue
            if not np.isfinite(atr[p2]) or abs(x[p1] - x[p2]) > 0.1 * atr[p2]:
                continue
            lvl = max(x[p1], x[p2]) if d == -1 else min(x[p1], x[p2])
            # не снят между пивотами
            mid = x[p1 + 1:p2]
            if len(mid) and ((d == -1 and mid.max() > lvl) or (d == 1 and mid.min() < lvl)):
                continue
            s = None
            for j in range(p2 + L, min(p2 + 50, F.n)):
                if (d == -1 and F.h[j] > lvl) or (d == 1 and F.l[j] < lvl):
                    s = j; break
            if s is None:
                break
            # FVG на подходе
            k_fvg = None
            for k in range(s, max(s - 20, 2) - 1, -1):
                if d == -1 and F.l[k] > F.h[k - 2]:
                    k_fvg = k; edge = F.h[k - 2]; break
                if d == 1 and F.h[k] < F.l[k - 2]:
                    k_fvg = k; edge = F.l[k - 2]; break
            if k_fvg is None:
                break
            for j in range(s, min(s + 11, F.n - 1)):
                body = F.o[j] > F.c[j] if d == -1 else F.c[j] > F.o[j]
                inv = F.c[j] < edge if d == -1 else F.c[j] > edge
                if body and inv:
                    if j > last_trig:
                        ext = F.h[s:j + 1].max() + 0.2 if d == -1 else F.l[s:j + 1].min() - 0.2
                        out.append((j + 1, d, None, -1, ext))
                        last_trig = j
                    break
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check2023", action="store_true", help="предрегистрированная проверка на 2023")
    args = ap.parse_args()
    if args.check2023:
        check_2023(args.bars, args.seed)
        return
    rng = np.random.default_rng(args.seed)
    P, df, ctx = C.prepare(args)
    mk = C.Monkey(P, rng)
    m1 = df.set_index("time")[["open", "high", "low", "close"]]
    ny = pd.DatetimeIndex(P.t).tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()
    kz = ((ny >= 2) & (ny < 5)) | ((ny >= 7) & (ny < 10))
    res, zs = [], []
    for tf, rule in TFS.items():
        F = S.Frame(S.resample(m1, rule), tf)
        sig = sorted(signals_side(F, -1) + signals_side(F, 1))
        cands = C.market_entries(P, F, sig)
        print(f"# {tf}: сигналов {len(cands)}", flush=True)
        for ex in EXITS:
            tab = C.outcomes_for(P, cands, ex, "ifvg")
            f = tab[:, 0].astype(int)
            for d1f, w in itertools.product(D1F, WINS):
                keep = np.ones(len(tab), bool) if w == "all" else kz[f]
                r, z = C.evaluate(P, ctx, mk, tab[keep], f"ifvg|{d1f}|all|off|off|{ex}")
                r["name"] = f"{tf}|{d1f}|{w}|{ex}"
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



def check_2023(bars, seed=1):
    """Предрегистрированная проверка (tester/results/ict-ifvg.md): M5, структура D1, килзоны, 3R,
    2023-02-01 — 2023-12-31, один прогон."""
    import fvg_sim as FS

    class A:
        pass
    a = A(); a.bars = bars
    P, df, ctx = C.prepare(a)
    t = pd.DatetimeIndex(P.t)
    P.period = np.where((t >= "2023-02-01") & (t < "2024-01-01"), 0, -1)   # 2023 — как «период 0»
    mk = C.Monkey(P, np.random.default_rng(seed))
    m1 = df.set_index("time")[["open", "high", "low", "close"]]
    ny = t.tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()
    kz = ((ny >= 2) & (ny < 5)) | ((ny >= 7) & (ny < 10))
    F = S.Frame(S.resample(m1, "5min"), "M5")
    cands = C.market_entries(P, F, sorted(signals_side(F, -1) + signals_side(F, 1)))
    tab = C.outcomes_for(P, cands, "tp3", "ifvg")
    tab = tab[kz[tab[:, 0].astype(int)]]
    r, _ = C.evaluate(P, ctx, mk, tab, "ifvg|struct|all|off|off|tp3")
    lab = FS.PERIODS[0][0]
    ok = r.get("n", 0) >= 50 and r.get("mean", -1) > 0 and r.get("p", 1) <= 0.05
    print(f"2023-02 — 2023-12: сделок {r.get('n', 0)}, R {r.get('mean', float('nan')):+.3f}, "
          f"PF {r.get('pf', float('nan')):.2f}, просадка {r.get('dd', float('nan')):.1f}R, "
          f"случайные {r.get('rnd', float('nan')):+.3f}, p {r.get('p', float('nan')):.3f} "
          f"→ {'ПОДТВЕРЖДЕНО' if ok else 'не подтверждено'} (n в периоде {r.get('n_' + lab)})")


if __name__ == "__main__":
    main()
