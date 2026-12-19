"""Идея ICT №1: свип ликвидности по направлению дня → слом структуры с FVG → лимитка на 50 % FVG.

Описание идеи — docs/idea-ict-models.md. Правила (покупка; продажа зеркально):
  * направление дня (d1):
      struct — структура D1 len 5 (как фильтр d1=struct в constructor.py);
      ict    — по двум последним закрытым D1: закрытие вчера выше хая позавчера — бычий день;
               вчера сняли лоу позавчера и закрылись выше него — бычий; вчера вышли за обе стороны
               позавчерашней свечи и закрылись внутри — день пропускаем (медвежий зеркально);
      off    — без направления: берём первый сетап дня в любую сторону.
  * уровень (lv): asia — минимум 00–07 UTC того же дня; pd — минимум прошлого дня; any — что
    снято первым.
  * окно (win), час начала бара свипа: 07-20 — 07:00–19:59 UTC; kz — килзоны ICT по Нью-Йорку
    02–05 и 07–10 (с переходом на летнее время). Свип, слом и выставление ордера — до конца окна.
  * свип: бар рабочего ТФ ушёл ниже уровня. Дальше следим за минимумом X после прокола.
  * слом (MSS): закрытие бара выше последнего подтверждённого пивота-максимума (2 бара слева и
    справа), стоявшего до бара минимума X; если пивота нет в 20 барах — максимум 5 баров до X.
    Новый минимум ниже X переносит X и уровень слома.
  * FVG в импульсе: бычий разрыв low[k] > high[k−2] при k−2 ≥ бар X и k ≤ бар слома + 1;
    берём последний. Нет разрыва — нет сделки.
  * вход: лимитка на покупку на середине разрыва (исполнение по Ask, как в fvg_sim), живёт до
    конца окна; отменяется, если цена раньше ушла ниже X. Стоп — X − 0.2 USD, не меньше 1 USD.
  * выход (ex): tp2 / tp3 — тейк 2R / 3R; liq — противоположная ликвидность (максимум Азии или
    прошлого дня — ближний из тех, что выше входа, округлён вниз до 0.5R, не меньше 1R, не
    больше 6R). Держим не
    дольше 5 суток (как constructor.py).
  * одна сделка в день.
Исполнение, издержки, случайные входы и поправка на перебор — из constructor.py (спред 0.25,
своп, Monkey: вход по рынку в случайную минуту того же периода и часа, тот же стоп и выход).
Оценка — 2024, 2025, январь–май 2026; июнь–октябрь 2026 (контроль) не открывается.

Использование:
    python3 tester/tools/ict_sweep.py --bars bars_XAUUSDm_M1.csv [--out grid.csv] [--trades t.csv]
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

SPREAD = C.SPREAD
TFS = {"M5": 5, "M15": 15, "H1": 60, "H1>M5": (60, 5), "H1>M15": (60, 15)}
LEVELS = ["asia", "pd", "any"]
D1S = ["struct", "ict", "off"]
WINS = ["07-20", "kz"]
EXITS = ["tp2", "tp3", "liq"]
SL_BUF = 0.2
STOP = "ext"       # ext — за экстремумом свипа (как 2026-12-14); zone — за дальним краем FVG


def d1_ict(D1):
    """Направление дня по двум последним закрытым D1 (значение на день i — по дням i−1, i−2)."""
    h, l, c = D1["high"].to_numpy(), D1["low"].to_numpy(), D1["close"].to_numpy()
    out = np.zeros(len(D1), int)
    for i in range(2, len(D1)):
        ph, pl, pc = h[i - 1], l[i - 1], c[i - 1]
        qh, ql = h[i - 2], l[i - 2]
        if ph > qh and pl < ql and ql <= pc <= qh:
            continue
        if pc > qh or (pl < ql and pc > ql):
            out[i] = 1
        elif pc < ql or (ph > qh and pc < qh):
            out[i] = -1
    return out


def pivot_highs(h, L=2):
    """ph[c] — подтверждённый пивот-максимум в c (известен на баре c + L)."""
    n = len(h)
    ph = np.zeros(n, bool)
    for c in range(L, n - L):
        w = h[c - L:c + L + 1]
        if h[c] == w.max() and h[c] > h[c - L:c].max():
            ph[c] = True
    return ph


def setups(P, m1, tfmin, ny_hour):
    if isinstance(tfmin, tuple):
        return setups_mtf(P, m1, tfmin[0], tfmin[1], ny_hour)
    return setups_tf(P, m1, tfmin, ny_hour)


def setups_mtf(P, m1, htf, ltf, ny_hour):
    """Свип на H1 (тень за уровнем, закрытие обратно) → слом и FVG на младшем ТФ после закрытия
    этой свечи H1 (поиск минимума X и уровня слома — с начала свечи свипа)."""
    hs = setups_tf(P, m1, htf, ny_hour, closeback=True)
    tf = C.S.resample(m1, f"{ltf}min")
    t = tf.index
    h, l, c = (tf[k].to_numpy() for k in ("high", "low", "close"))
    out = []
    phs = {1: pivot_highs(h), -1: pivot_highs(-l)}
    for s in hs:
        side = s["side"]
        hh, ll, cc = (h, l, c) if side == 1 else (-l, -h, -c)
        a = int(np.searchsorted(t, s["sweep_start"].to_datetime64()))
        b = int(np.searchsorted(t, s["until"].to_datetime64()))
        blk = np.arange(a, b)
        if len(blk) < 3:
            continue
        lvl = s["level"] * side
        r = find_one(blk, hh, ll, cc, phs[side], {"x": np.full(len(t), lvl)}, "x",
                     min_place=int(np.searchsorted(t, s["place"].to_datetime64())) - 1)
        if r is None:
            continue
        j_place, ce, X, far = r
        out.append(dict(s, place=t[j_place] + pd.Timedelta(minutes=ltf), ce=side * ce, X=side * X,
                        far=side * far))
    return out


def setups_tf(P, m1, tfmin, ny_hour, closeback=False):
    """Все сетапы по дням: для каждого дня, стороны и уровня — первый сетап в окне.
    Возврат: список словарей (день, сторона, уровень, окно, бар выставления, цена, X, цели)."""
    tf = C.S.resample(m1, f"{tfmin}min")
    D1 = C.S.resample(m1, "1D")
    t = tf.index
    o, h, l, c = (tf[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(tf)
    day = t.normalize()
    dkey = day.where(t.dayofweek != 6, day + pd.Timedelta(days=1))
    dpos = D1.index.get_indexer(dkey)
    pdh = np.where(dpos > 0, D1["high"].to_numpy()[np.maximum(dpos - 1, 0)], np.nan)
    pdl = np.where(dpos > 0, D1["low"].to_numpy()[np.maximum(dpos - 1, 0)], np.nan)
    asia = m1[m1.index.hour < 7].groupby(m1.index.normalize()[m1.index.hour < 7]).agg(
        high=("high", "max"), low=("low", "min")).reindex(day)
    ah, al = asia["high"].to_numpy(), asia["low"].to_numpy()
    nyh = ny_hour(t)
    in_win = {"07-20": (t.hour >= 7) & (t.hour < 20),
              "kz": ((nyh >= 2) & (nyh < 5)) | ((nyh >= 7) & (nyh < 10))}
    end_time = t + pd.Timedelta(minutes=tfmin)
    # переворот для продаж: работаем с −цены, тогда продажа = покупка
    out = []
    for side in (1, -1):
        hh, ll, cc = (h, l, c) if side == 1 else (-l, -h, -c)
        ph = pivot_highs(hh)
        lv = {"asia": al if side == 1 else -ah, "pd": pdl if side == 1 else -pdh}
        tgt = [ah if side == 1 else -al, pdh if side == 1 else -pdl]
        for wname, wm in in_win.items():
            # дни: блоки баров одного торгового дня внутри окна
            idx = np.flatnonzero(wm & (t.hour >= 7))
            if not len(idx):
                continue
            brk = np.flatnonzero(np.diff(dkey[idx].values.astype("int64")) != 0) + 1
            for blk in np.split(idx, brk):
                for lname in LEVELS:
                    if closeback:
                        s = sweep_bar(blk, ll, cc, lv, lname)
                        if s is None:
                            continue
                        j, level = s
                        out.append(dict(day=dkey[blk[0]], side=side, lv=lname, win=wname, tf=tfmin,
                                        sweep_start=t[j], place=end_time[j], until=end_time[blk[-1]],
                                        level=side * level, tg=[side * g[blk[0]] for g in tgt
                                                                 if np.isfinite(g[blk[0]])]))
                        continue
                    s = find_one(blk, hh, ll, cc, ph, lv, lname)
                    if s is None:
                        continue
                    j_place, ce, X, far = s
                    tg = [g[blk[0]] for g in tgt]
                    out.append(dict(day=dkey[blk[0]], side=side, lv=lname, win=wname, tf=tfmin,
                                    place=end_time[j_place], until=end_time[blk[-1]],
                                    ce=side * ce, X=side * X, far=side * far,
                                    tg=[side * x for x in tg if np.isfinite(x)]))
    return out


def level_of(lv, lname, j):
    if lname == "any":
        levels = [x for x in (lv["asia"][j], lv["pd"][j]) if np.isfinite(x)]
        return max(levels) if levels else np.nan
    return lv[lname][j]


def sweep_bar(blk, ll, cc, lv, lname):
    """Первый бар окна, ушедший тенью ниже уровня и закрывшийся выше него. Если первый прокол
    закрылся ниже — день пропускаем (это пробой, а не свип)."""
    for j in blk:
        level = level_of(lv, lname, j)
        if not np.isfinite(level):
            return None
        if ll[j] < level:
            return (j, level) if cc[j] > level else None
    return None


def find_one(blk, hh, ll, cc, ph, lv, lname, min_place=-1):
    """Первый сетап в блоке баров окна. Возврат (бар выставления, середина FVG, X, дальний край).
    min_place — слом засчитывается не раньше этого бара (для свипа на старшем ТФ)."""
    for j in blk:
        if lname == "any":
            levels = [x for x in (lv["asia"][j], lv["pd"][j]) if np.isfinite(x)]
            if not levels:
                return None
            level = max(levels)                      # снятый первым — ближний к цене сверху
        else:
            level = lv[lname][j]
            if not np.isfinite(level):
                return None
        if ll[j] >= level:
            continue
        # свип на баре j; ищем слом до конца блока
        m = j
        last = blk[-1]
        k = j
        while k <= last:
            if ll[k] < ll[m]:
                m = k
            # уровень слома: последний пивот, подтверждённый до бара m (центр ≤ m − 2)
            lo = max(m - 20, 0)
            cand = np.flatnonzero(ph[lo:m])
            mss = hh[lo + cand[-1]] if len(cand) else hh[max(m - 5, 0):m].max() if m > 0 else np.nan
            if k > m and k >= min_place and cc[k] > mss:
                # FVG в импульсе m … k+1
                best = None
                for q in range(m + 2, min(k + 1, last) + 1):
                    if ll[q] > hh[q - 2]:
                        best = q
                if best is None:
                    return None
                place = max(k, best)
                return place, (ll[best] + hh[best - 2]) / 2, ll[m], hh[best - 2]
            k += 1
        return None
    return None


def simulate(P, s, ex):
    """Лимитка по сетапу s на минутах. Возврат (минута входа, направление, цена, стоп USD, R, выход)
    или None."""
    d = s["side"]
    f0 = int(np.searchsorted(P.t, s["place"].to_datetime64()))
    f1 = int(np.searchsorted(P.t, s["until"].to_datetime64()))
    if f0 >= f1:
        return None
    sl = s["X"] - d * SL_BUF
    if STOP == "zone":                 # короткий стоп за дальним краем FVG (идея 3 scalping_lab)
        sl = max(sl, s["far"] - 0.1) if d == 1 else min(sl, s["far"] + 0.1)
    h, l = P.h[f0:f1], P.l[f0:f1]
    if d == 1:
        fill = l + SPREAD <= s["ce"]
        dead = l <= sl
    else:
        fill = h >= s["ce"]
        dead = h + SPREAD >= sl
    kf = int(np.argmax(fill)) if fill.any() else -1
    kd = int(np.argmax(dead)) if dead.any() else -1
    if kf < 0 or (kd >= 0 and kd < kf):
        return None
    f = f0 + kf
    entry = min(s["ce"], P.o[f] + SPREAD) if d == 1 else max(s["ce"], P.o[f])
    sd = max(d * (entry - sl), C.MIN_STOP)
    if ex == "liq":
        rr = [d * (x - entry) / sd for x in s["tg"]]
        rr = [x for x in rr if x >= 1.0]
        if not rr:
            return None
        ex = f"tp{min(np.floor(min(rr) * 2) / 2, 6.0):.1f}"
    r, ie = C.exit_trade(P, f, d, entry, sd, ex)
    return f, d, entry, sd, r, ie, ex


def monkey_sims(mk, rows):
    """Случайные входы: у каждой сделки свой выход (у liq — своя цель)."""
    acc = np.zeros(C.RUNS)
    for k, hr, d, sd, ex in rows:
        pool = mk.outcomes(int(k), int(d), sd, ex, "ict")
        same = pool[pool[:, 0] == hr, 1]
        if len(same) < 8:
            same = pool[:, 1]
        acc += same[mk.rng.integers(0, len(same), C.RUNS)]
    return acc / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--trades", default=None)
    ap.add_argument("--stop", default="ext", choices=["ext", "zone"])
    ap.add_argument("--exits", default="tp2,tp3,liq")
    args = ap.parse_args()
    global STOP, EXITS
    STOP = args.stop
    EXITS = args.exits.split(",")
    rng = np.random.default_rng(args.seed)
    P = FS.Path(args.bars, start="2023-01-01")
    m1 = P.df.set_index("time")[["open", "high", "low", "close"]]
    st, _, _ = C.day_series(P, P.df)
    D1 = C.S.resample(m1, "1D")
    ict = pd.Series(d1_ict(D1), index=D1.index)

    def ny_hour(t):
        return t.tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()

    mk = C.Monkey(P, rng)
    res, zs, alltr = [], [], []
    for tfn, tfm in TFS.items():
        ss = setups(P, m1, tfm, ny_hour)
        print(f"# {tfn}: сетапов {len(ss)}", flush=True)
        sims = {ex: [] for ex in EXITS}
        for s in ss:
            for ex in EXITS:
                x = simulate(P, s, ex)
                if x is not None:
                    sims[ex].append((s, x))
        for lv, d1, win, ex in itertools.product(LEVELS, D1S, WINS, EXITS):
            name = f"{tfn}|{lv}|{d1}|{win}|{ex}"
            rows = []
            for s, x in sims[ex]:
                if s["lv"] != lv or s["win"] != win:
                    continue
                f = x[0]
                per = P.period[f]
                if per < 0 or per >= C.NP:
                    continue
                if d1 == "struct" and st[f] != s["side"]:
                    continue
                if d1 == "ict" and ict.get(s["day"], 0) != s["side"]:
                    continue
                rows.append((s["day"], f, per) + x)
            rows.sort(key=lambda r: r[1])
            taken, used = [], set()
            busy = -1
            for r in rows:                       # одна сделка в день, одна позиция за раз
                if r[0] in used or r[1] <= busy:
                    continue
                taken.append(r); used.add(r[0]); busy = r[8]
            out = {"name": name, "n": len(taken)}
            if not taken:
                res.append(out)
                continue
            R = np.array([r[7] for r in taken])
            per = np.array([r[2] for r in taken])
            for k, (lab, _, _) in enumerate(FS.PERIODS):
                rk = R[per == k]
                out[f"n_{lab}"] = len(rk); out[f"R_{lab}"] = rk.mean() if len(rk) else np.nan
            gl = -R[R < 0].sum()
            eq = np.cumsum(R)
            out.update(mean=R.mean(), win=(R > 0).mean(), pf=R[R > 0].sum() / gl if gl > 0 else np.inf,
                       dd=float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])),
                       sd_usd=float(np.median([r[6] for r in taken])))
            sm = monkey_sims(mk, [(r[2], P.hour[r[1]], r[4], r[6], r[9]) for r in taken])
            sdv = sm.std() if sm.std() > 0 else np.nan
            out.update(rnd=sm.mean(), p=float((sm >= R.mean()).mean()), z=(R.mean() - sm.mean()) / sdv)
            res.append(out); zs.append((sm - sm.mean()) / sdv)
            for r in taken:
                alltr.append(dict(combo=name, time=P.t[r[1]], side=r[4], entry=r[5], sd=r[6], R=r[7]))
        print(f"# {tfn}: готово", flush=True)
    zmax = np.nanmax(np.vstack(zs), axis=0)
    for r in res:
        if "z" in r and np.isfinite(r["z"]):
            r["p_max"] = float((zmax >= r["z"]).mean())
    df = pd.DataFrame(res)
    df["passed"] = [C.passed(r) for r in res]
    if args.out:
        df.sort_values("z", ascending=False).to_csv(args.out, index=False)
    if args.trades:
        pd.DataFrame(alltr).to_csv(args.trades, index=False)
    print(f"\nсочетаний {len(res)}, со сделками {len(zs)}, прошли {int(df['passed'].sum())}")
    print(f"максимум z случайных: медиана {np.median(zmax):.2f}, 90 % {np.quantile(zmax, 0.9):.2f}")
    for r in sorted([r for r in res if "z" in r and np.isfinite(r["z"])], key=lambda r: -r["z"])[:25]:
        print(C.line(r) + f" стоп~{r['sd_usd']:.1f}$" + ("  ПРОШЛО" if C.passed(r) else ""))
    print("\nH1 (основной ТФ):")
    for r in res:
        if r["name"].startswith("H1|") and "mean" in r:
            print(C.line(r) + f" стоп~{r['sd_usd']:.1f}$")


if __name__ == "__main__":
    main()
