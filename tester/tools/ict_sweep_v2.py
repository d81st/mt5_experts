"""Идея ICT №1, два варианта со схем (docs/idea-ict-models.md, «Дополнения после просмотра схем»).

Основа та же, что в ict_sweep.py (свип уровня Азии / прошлого дня → слом структуры, те же ТФ,
уровни, фильтры направления дня и окна, одна сделка в день, исполнение и издержки из
constructor.py). Меняются вход и цель:

  * вход (entry):
      ce    — как в первой проверке: лимитка на середине последнего FVG импульса (FVG обязателен);
      fib71 — модель 4 шагов: фибо 1 = минимум свипа X, 0 = максимум импульса от X до бара слома
              включительно (H); лимитка на уровне 0.71, то есть H − 0.71·(H − X). FVG не нужен.
              Ордер выставляется после закрытия бара слома и живёт до конца окна; отменяется,
              если цена раньше ушла ниже X.
  * стоп — X − 0.2 USD, не меньше 1 USD (как раньше).
  * выход (ex):
      rng5  / rng20 — цель на противоположной границе диапазона: максимум последних 5 / 20 дней
              до дня сетапа (для продаж — минимум). Цель в R округляется вниз до 0.5R,
              не больше 8R; если до неё меньше 1R — сделки нет;
      fib0  — только для fib71: цель на уровне 0 (H), в R округляется вниз до 0.1R;
      tp3   — только для fib71: тейк 3R (для сравнения с первой проверкой).
    Держим не дольше 5 суток.

Сетка: 5 ТФ × 3 уровня × 3 фильтра дня × 2 окна × 5 пар (ce|rng5, ce|rng20, fib71|fib0,
fib71|tp3, fib71|rng5) = 450 сочетаний. Поправка на перебор — по этим 450.
Оценка — 2024, 2025, январь–май 2026 (как в первой проверке); июнь–октябрь 2026 — контроль,
открывается только для сочетаний, прошедших отбор; холдаут с 2026-10-16 не читается.

Использование:
    python3 tester/tools/ict_sweep_v2.py --bars bars_XAUUSDm_M1.csv [--out grid.csv]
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
import ict_sweep as I  # noqa: E402

SPREAD = C.SPREAD
VARIANTS = [("ce", "rng5"), ("ce", "rng20"), ("fib71", "fib0"), ("fib71", "tp3"), ("fib71", "rng5")]
FIB = 0.71


def find_one(blk, hh, ll, cc, ph, lv, lname, entry, min_place=-1):
    """Как ict_sweep.find_one, но возвращает (бар выставления, цена лимитки, X, H)."""
    for j in blk:
        level = I.level_of(lv, lname, j)
        if not np.isfinite(level):
            return None
        if ll[j] >= level:
            continue
        m = j
        last = blk[-1]
        k = j
        while k <= last:
            if ll[k] < ll[m]:
                m = k
            lo = max(m - 20, 0)
            cand = np.flatnonzero(ph[lo:m])
            mss = hh[lo + cand[-1]] if len(cand) else hh[max(m - 5, 0):m].max() if m > 0 else np.nan
            if k > m and k >= min_place and cc[k] > mss:
                H = hh[m:k + 1].max()
                if entry == "fib71":
                    return k, H - FIB * (H - ll[m]), ll[m], H
                best = None
                for q in range(m + 2, min(k + 1, last) + 1):
                    if ll[q] > hh[q - 2]:
                        best = q
                if best is None:
                    return None
                place = max(k, best)
                return place, (ll[best] + hh[best - 2]) / 2, ll[m], max(H, hh[m:place + 1].max())
            k += 1
        return None
    return None


def day_ranges(D1, dpos, n):
    hi, lo = D1["high"].to_numpy(), D1["low"].to_numpy()
    out = {}
    for w in (5, 20):
        rh = pd.Series(hi).rolling(w).max().shift(1).to_numpy()   # дни до текущего
        rl = pd.Series(lo).rolling(w).min().shift(1).to_numpy()
        ok = dpos >= 0
        out[w] = (np.where(ok, rh[np.maximum(dpos, 0)], np.nan), np.where(ok, rl[np.maximum(dpos, 0)], np.nan))
    return out


def setups_tf(m1, tfmin, ny_hour, entry, closeback=False):
    tf = C.S.resample(m1, f"{tfmin}min")
    D1 = C.S.resample(m1, "1D")
    t = tf.index
    h, l, c = (tf[k].to_numpy() for k in ("high", "low", "close"))
    day = t.normalize()
    dkey = day.where(t.dayofweek != 6, day + pd.Timedelta(days=1))
    dpos = D1.index.get_indexer(dkey)
    pdh = np.where(dpos > 0, D1["high"].to_numpy()[np.maximum(dpos - 1, 0)], np.nan)
    pdl = np.where(dpos > 0, D1["low"].to_numpy()[np.maximum(dpos - 1, 0)], np.nan)
    asia = m1[m1.index.hour < 7].groupby(m1.index.normalize()[m1.index.hour < 7]).agg(
        high=("high", "max"), low=("low", "min")).reindex(day)
    ah, al = asia["high"].to_numpy(), asia["low"].to_numpy()
    rngs = day_ranges(D1, dpos, len(t))
    nyh = ny_hour(t)
    in_win = {"07-20": (t.hour >= 7) & (t.hour < 20),
              "kz": ((nyh >= 2) & (nyh < 5)) | ((nyh >= 7) & (nyh < 10))}
    end_time = t + pd.Timedelta(minutes=tfmin)
    out = []
    for side in (1, -1):
        hh, ll, cc = (h, l, c) if side == 1 else (-l, -h, -c)
        ph = I.pivot_highs(hh)
        lv = {"asia": al if side == 1 else -ah, "pd": pdl if side == 1 else -pdh}
        for wname, wm in in_win.items():
            idx = np.flatnonzero(wm & (t.hour >= 7))
            if not len(idx):
                continue
            brk = np.flatnonzero(np.diff(dkey[idx].values.astype("int64")) != 0) + 1
            for blk in np.split(idx, brk):
                j0 = blk[0]
                rg = {w: (rngs[w][0][j0] if side == 1 else rngs[w][1][j0]) for w in (5, 20)}
                base = dict(day=dkey[j0], side=side, win=wname, tf=tfmin, until=end_time[blk[-1]],
                            rng5=rg[5], rng20=rg[20])
                for lname in I.LEVELS:
                    if closeback:
                        s = I.sweep_bar(blk, ll, cc, lv, lname)
                        if s is None:
                            continue
                        j, level = s
                        out.append(dict(base, lv=lname, sweep_start=t[j], place=end_time[j],
                                        level=side * level))
                        continue
                    s = find_one(blk, hh, ll, cc, ph, lv, lname, entry)
                    if s is None:
                        continue
                    j_place, px, X, H = s
                    out.append(dict(base, lv=lname, place=end_time[j_place], ce=side * px,
                                    X=side * X, H=side * H))
    return out


def setups_mtf(m1, htf, ltf, ny_hour, entry):
    hs = setups_tf(m1, htf, ny_hour, entry, closeback=True)
    tf = C.S.resample(m1, f"{ltf}min")
    t = tf.index
    h, l, c = (tf[k].to_numpy() for k in ("high", "low", "close"))
    out = []
    phs = {1: I.pivot_highs(h), -1: I.pivot_highs(-l)}
    for s in hs:
        side = s["side"]
        hh, ll, cc = (h, l, c) if side == 1 else (-l, -h, -c)
        a = int(np.searchsorted(t, s["sweep_start"].to_datetime64()))
        b = int(np.searchsorted(t, s["until"].to_datetime64()))
        blk = np.arange(a, b)
        if len(blk) < 3:
            continue
        r = find_one(blk, hh, ll, cc, phs[side], {"x": np.full(len(t), s["level"] * side)}, "x", entry,
                     min_place=int(np.searchsorted(t, s["place"].to_datetime64())) - 1)
        if r is None:
            continue
        j_place, px, X, H = r
        out.append(dict(s, place=t[j_place] + pd.Timedelta(minutes=ltf), ce=side * px, X=side * X,
                        H=side * H))
    return out


def setups(m1, tfm, ny_hour, entry):
    if isinstance(tfm, tuple):
        return setups_mtf(m1, tfm[0], tfm[1], ny_hour, entry)
    return setups_tf(m1, tfm, ny_hour, entry)


def simulate(P, s, ex):
    d = s["side"]
    f0 = int(np.searchsorted(P.t, s["place"].to_datetime64()))
    f1 = int(np.searchsorted(P.t, s["until"].to_datetime64()))
    if f0 >= f1:
        return None
    sl = s["X"] - d * I.SL_BUF
    h, l = P.h[f0:f1], P.l[f0:f1]
    if d == 1:
        fill, dead = l + SPREAD <= s["ce"], l <= sl
    else:
        fill, dead = h >= s["ce"], h + SPREAD >= sl
    kf = int(np.argmax(fill)) if fill.any() else -1
    kd = int(np.argmax(dead)) if dead.any() else -1
    if kf < 0 or (kd >= 0 and kd < kf):
        return None
    f = f0 + kf
    entry = min(s["ce"], P.o[f] + SPREAD) if d == 1 else max(s["ce"], P.o[f])
    sd = max(d * (entry - sl), C.MIN_STOP)
    if ex in ("rng5", "rng20"):
        g = s[ex]
        if not np.isfinite(g):
            return None
        rr = d * (g - entry) / sd
        if rr < 1.0:
            return None
        ex = f"tp{min(np.floor(rr * 2) / 2, 8.0):.1f}"
    elif ex == "fib0":
        rr = d * (s["H"] - entry) / sd
        if rr < 0.5:
            return None
        ex = f"tp{np.floor(rr * 10) / 10:.1f}"
    r, ie = C.exit_trade(P, f, d, entry, sd, ex)
    return f, d, entry, sd, r, ie, ex


def evaluate(P, mk, st, ict, sims, name, lv, d1, win, ctrl=False):
    hi = C.NP + 1 if ctrl else C.NP
    rows = []
    for s, x in sims:
        if s["lv"] != lv or s["win"] != win:
            continue
        f = x[0]
        per = P.period[f]
        if per < 0 or per >= hi:
            continue
        if d1 == "struct" and st[f] != s["side"]:
            continue
        if d1 == "ict" and ict.get(s["day"], 0) != s["side"]:
            continue
        rows.append((s["day"], f, per) + x)
    rows.sort(key=lambda r: r[1])
    taken, used, busy = [], set(), -1
    for r in rows:
        if r[0] in used or r[1] <= busy:
            continue
        taken.append(r); used.add(r[0]); busy = r[8]
    out = {"name": name}
    per = np.array([r[2] for r in taken], int)
    R = np.array([r[7] for r in taken])
    if ctrl:
        m = per == C.NP
        out.update(n_ctrl=int(m.sum()), R_ctrl=R[m].mean() if m.any() else np.nan)
        return out, None
    out["n"] = len(taken)
    if not taken:
        return out, None
    for k, (lab, _, _) in enumerate(FS.PERIODS):
        rk = R[per == k]
        out[f"n_{lab}"] = len(rk); out[f"R_{lab}"] = rk.mean() if len(rk) else np.nan
    gl = -R[R < 0].sum()
    eq = np.cumsum(R)
    out.update(mean=R.mean(), win=(R > 0).mean(), pf=R[R > 0].sum() / gl if gl > 0 else np.inf,
               dd=float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])),
               sd_usd=float(np.median([r[6] for r in taken])),
               tgt=float(np.median([float(r[9][2:]) for r in taken])))
    sm = I.monkey_sims(mk, [(r[2], P.hour[r[1]], r[4], r[6], r[9]) for r in taken])
    sdv = sm.std() if sm.std() > 0 else np.nan
    out.update(rnd=sm.mean(), p=float((sm >= R.mean()).mean()), z=(R.mean() - sm.mean()) / sdv)
    return out, (sm - sm.mean()) / sdv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    P = FS.Path(args.bars, start="2023-01-01")
    if P.t[-1] >= np.datetime64("2026-10-16"):
        sys.exit("в данных есть холдаут (с 2026-10-16) — обрежьте файл")
    m1 = P.df.set_index("time")[["open", "high", "low", "close"]]
    st, _, _ = C.day_series(P, P.df)
    D1 = C.S.resample(m1, "1D")
    ict = pd.Series(I.d1_ict(D1), index=D1.index)

    def ny_hour(t):
        return t.tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()

    mk = C.Monkey(P, rng)
    res, zs, keep = [], [], {}
    for tfn, tfm in I.TFS.items():
        ss = {e: setups(m1, tfm, ny_hour, e) for e in ("ce", "fib71")}
        print(f"# {tfn}: сетапов ce {len(ss['ce'])}, fib71 {len(ss['fib71'])}", flush=True)
        for e, ex in VARIANTS:
            sims = []
            for s in ss[e]:
                x = simulate(P, s, ex)
                if x is not None:
                    sims.append((s, x))
            keep[(tfn, e, ex)] = sims
            for lv, d1, win in itertools.product(I.LEVELS, I.D1S, I.WINS):
                name = f"{tfn}|{lv}|{d1}|{win}|{e}|{ex}"
                out, z = evaluate(P, mk, st, ict, sims, name, lv, d1, win)
                res.append(out)
                if z is not None:
                    zs.append(z)
        print(f"# {tfn}: готово", flush=True)
    zmax = np.nanmax(np.vstack(zs), axis=0)
    for r in res:
        if "z" in r and np.isfinite(r["z"]):
            r["p_max"] = float((zmax >= r["z"]).mean())
    df = pd.DataFrame(res)
    df["passed"] = [C.passed(r) for r in res]
    # контроль июнь–октябрь 2026 — только для прошедших
    for r in res:
        if C.passed(r):
            tfn, lv, d1, win, e, ex = r["name"].split("|")
            c, _ = evaluate(P, mk, st, ict, keep[(tfn, e, ex)], r["name"], lv, d1, win, ctrl=True)
            r.update(c)
            print(f"контроль {r['name']}: n={c['n_ctrl']} R={c['R_ctrl']:+.3f}")
    df = pd.DataFrame(res)
    df["passed"] = [C.passed(r) for r in res]
    if args.out:
        df.sort_values("z", ascending=False).to_csv(args.out, index=False)
    print(f"\nсочетаний {len(res)}, со сделками {len(zs)}, прошли {int(df['passed'].sum())}")
    print(f"максимум z случайных: медиана {np.median(zmax):.2f}, 90 % {np.quantile(zmax, 0.9):.2f}")
    for r in sorted([r for r in res if "z" in r and np.isfinite(r["z"])], key=lambda r: -r["z"])[:30]:
        print(C.line(r) + f" стоп~{r['sd_usd']:.1f}$ цель~{r['tgt']:.1f}R" + ("  ПРОШЛО" if C.passed(r) else ""))


if __name__ == "__main__":
    main()
