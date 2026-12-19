"""Модель scalping_lab (docs/idea-scalping-lab.md, идея 1): золото M1–M5.

Покупка (продажа зеркально, через −цены):
  * свип: бар рабочего ТФ ушёл ниже ещё не снятого пивот-минимума (LIQ_L баров слева и справа:
    в переборе 2 и 8; не старше LOOK баров); дальше следим за минимумом X;
  * слом (MSS): закрытие выше последнего пивот-максимума, стоявшего до бара X (нет пивота в 20
    барах — максимум 5 баров до X), не позже MSS_WAIT баров после X; новый минимум переносит X;
  * в импульсе от X до слома (+1 бар) есть бычий FVG (low[q] > high[q−2]); берём последний;
  * свип и слом — в килзонах по Нью-Йорку: 02–05 и 07–10 (летнее время учтено);
  * зона старшего ТФ (htf=on): X лежит в живом бычьем FVG или OB на M15 или H1 (X ≤ верх зоны,
    зона ещё не пробита закрытием ниже низа), и X ниже середины диапазона последних 24 ч H1;
  * вход (en): ob — лимит на цене открытия последней медвежьей свечи перед импульсом
    (OB Open); fvg — лимит на ближнем крае FVG (low[q]);
  * стоп (sl): zone — за зоной входа: у ob — середина тела OB (OB MT) − 0.1, у fvg — дальний
    край FVG − 0.1; ext — за X − 0.2. Стоп не ниже X − 0.2, не меньше MIN_STOP (1 USD);
  * выход (ex): liq — цель = максимум за LOOK баров до X (откуда началось колено), RR округлён
    вниз до 0.5, не меньше 2, не больше 10; tp3 / tp5 — фиксированные;
  * лимит живёт 60 минут; снимается, если раньше цена дошла до стопа или до цели;
  * фильтр d1: off или struct (структура D1, как в constructor.py);
  * одна позиция за раз, не больше двух сделок в день.
Исполнение, издержки, случайные входы и поправка на перебор — из constructor.py.
Оценка — 2024, 2025, январь–май 2026; июнь–октябрь 2026 (контроль) не открывается.

Использование:
    python3 tester/tools/slab_model.py --bars bars_XAUUSDm_M1.csv --out grid.csv
    python3 tester/tools/slab_model.py --bars ... --calib calib.csv   # сверка со сделками автора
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
TFS = {"M1": 1, "M3": 3, "M5": 5}
HTF = ["off", "on"]
ENS = ["ob", "fvg"]
SLS = ["zone", "ext"]
EXITS = ["liq", "tp3", "tp5"]
D1S = ["off", "struct"]
LIQS = [2, 8]        # сила пивота ликвидности в переборе
SMTS = ["off"]       # с --partner: off / on (расхождение с парной валютой)
K = 1.0              # масштаб долларовых отступов к цене символа (золото — 1)
LOOK = 60          # баров рабочего ТФ: срок жизни пивота и окно поиска цели
MSS_WAIT = 30      # баров от X до слома
ORDER_MIN = 60     # минут жизни лимитки
PER_DAY = 2
LIQ_L = 2           # сила пивота ликвидности (баров слева и справа)
ZONE_DAYS = 5


def pivots(h, L=2):
    n = len(h)
    ph = np.zeros(n, bool)
    for c in range(L, n - L):
        w = h[c - L:c + L + 1]
        if h[c] == w.max() and h[c] > h[c - L:c].max():
            ph[c] = True
    return ph


def ny_hour(t):
    return pd.DatetimeIndex(t).tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()


# ── зоны старшего ТФ ───────────────────────────────────────────────────

def htf_zones(m1, minutes, side):
    """Бычьи (side=1) зоны FVG и OB на ТФ minutes. Возврат массивов: время готовности, низ, верх,
    время пробоя (первое закрытие ниже низа после готовности; NaT → не пробита)."""
    tf = m1.resample(f"{minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    t = tf.index.to_numpy()
    o, h, l, c = (tf[k].to_numpy() for k in ("open", "high", "low", "close"))
    if side == -1:
        o, h, l, c = -o, -l, -h, -c
    step = np.timedelta64(minutes, "m")
    ready, bot, top = [], [], []
    for k in range(2, len(tf)):
        if l[k] > h[k - 2]:                                   # FVG
            ready.append(t[k] + step); bot.append(h[k - 2]); top.append(l[k])
        if c[k - 1] < o[k - 1] and c[k] > h[k - 1]:           # OB: медвежья свеча, следующая закрылась выше её хая
            ready.append(t[k] + step); bot.append(l[k - 1]); top.append(h[k - 1])
    ready, bot, top = np.array(ready), np.array(bot), np.array(top)
    # пробой: первое закрытие ниже низа после готовности
    close_t = t + step
    brk = np.full(len(ready), np.datetime64("NaT", "ns"))
    order = np.argsort(bot)
    # простой проход: для каждой зоны ищем первое закрытие ниже низа (векторно по блокам)
    start = np.searchsorted(close_t, ready, side="left")
    for i in range(len(ready)):
        s = start[i]
        e = min(len(c), s + 24 * 60 * ZONE_DAYS // minutes + 1)
        w = np.flatnonzero(c[s:e] < bot[i])
        if len(w):
            brk[i] = close_t[s + w[0]]
    del order
    return ready, bot, top, brk


class Zones:
    def __init__(self, m1):
        self.z = {}
        for side in (1, -1):
            parts = [htf_zones(m1, mm, side) for mm in (15, 60)]
            self.z[side] = tuple(np.concatenate([p[i] for p in parts]) for i in range(4))
        h1 = m1.resample("60min", label="left", closed="left").agg({"high": "max", "low": "min"}).dropna()
        self.h1t = (h1.index + pd.Timedelta("60min")).to_numpy()
        self.h1h, self.h1l = h1["high"].to_numpy(), h1["low"].to_numpy()

    def ok(self, side, t, X):
        """X (в реальных ценах) в живой зоне стороны side на момент t и в нужной половине 24 ч."""
        k = np.searchsorted(self.h1t, t, side="right")
        if k < 24:
            return False
        hi, lo = self.h1h[k - 24:k].max(), self.h1l[k - 24:k].min()
        mid = (hi + lo) / 2
        if (side == 1 and X >= mid) or (side == -1 and X <= mid):
            return False
        ready, bot, top, brk = self.z[side]
        x = side * X
        m = ((ready <= t) & (ready >= t - np.timedelta64(ZONE_DAYS, "D")) & (x <= top)
             & (np.isnat(brk) | (brk > t)) & (x >= bot - (top - bot)))
        return bool(m.any())


# ── сетапы ─────────────────────────────────────────────────────────────

def scan(m1, minutes, zones):
    """Все сетапы на ТФ minutes. Возврат списка словарей (реальные цены)."""
    if minutes == 1:
        tf = m1
    else:
        tf = m1.resample(f"{minutes}min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    t = tf.index.to_numpy()
    step = np.timedelta64(minutes, "m")
    nyh = ny_hour(tf.index)
    kz = ((nyh >= 2) & (nyh < 5)) | ((nyh >= 7) & (nyh < 10))
    O, H, Lo, Cl = (tf[k].to_numpy() for k in ("open", "high", "low", "close"))
    out = []
    for side in (1, -1):
        if side == 1:
            o, h, l, c = O, H, Lo, Cl
        else:
            o, h, l, c = -O, -Lo, -H, -Cl
        pl = pivots(-l, LIQ_L)   # пивот-минимумы (ликвидность)
        ph = pivots(h)
        n = len(tf)
        active = []              # (цена, бар центра) неснятых пивот-минимумов
        j = 2 * LIQ_L
        while j < n:
            # подтверждаем пивот с центром j − LIQ_L
            cc = j - LIQ_L
            if pl[cc]:
                active.append((l[cc], cc))
            active = [(p, b) for p, b in active if j - b <= LOOK]
            if not kz[j] or not active:
                j += 1
                continue
            swept = [(p, b) for p, b in active if l[j] < p]
            if not swept:
                j += 1
                continue
            lvl_b = max(swept)[1]           # снятый уровень — ближний к цене
            active = [(p, b) for p, b in active if l[j] >= p]
            m = j
            k = j
            res = None
            while k < n and k - m <= MSS_WAIT and kz[k]:
                if l[k] < l[m]:
                    m = k
                lo_ = max(m - 20, 0)
                cand = np.flatnonzero(ph[lo_:m])
                mss = h[lo_ + cand[-1]] if len(cand) else h[max(m - 5, 0):m].max()
                if k > m and c[k] > mss:
                    best = None
                    for q in range(m + 2, min(k + 1, n - 1) + 1):
                        if l[q] > h[q - 2]:
                            best = q
                    if best is not None:
                        res = (k, best)
                    break
                k += 1
            if res is None:
                j = max(k, j + 1)
                continue
            k, q = res
            place = max(k, q)
            bear = [b for b in range(max(m - 5, 0), q) if c[b] < o[b]]
            X = l[m]
            tgt = h[max(m - LOOK, 0):m].max()
            s = dict(side=side, t_x=t[m], t_lvl=t[lvl_b], place=t[place] + step, X=side * X, tgt=side * tgt,
                     fvg_top=side * l[q], fvg_bot=side * h[q - 2], close=side * c[place], tf=minutes)
            if bear:
                b = bear[-1]
                s.update(ob_open=side * o[b], ob_mt=side * (o[b] + c[b]) / 2)
            s["htf"] = zones.ok(side, t[m], side * X) if zones is not None else False
            out.append(s)
            j = place + 1
    return out


class Partner:
    """Парный символ для SMT: минутные хаи и лои."""

    def __init__(self, path):
        d = pd.read_csv(path, usecols=["time", "high", "low"])
        d["time"] = pd.to_datetime(d["time"], format="%Y.%m.%d %H:%M")
        d = d[d["time"] < "2026-10-16"]
        self.t = d["time"].to_numpy()
        self.h, self.l = d["high"].to_numpy(float), d["low"].to_numpy(float)

    def _ext(self, t0, t1, side):
        a, b = np.searchsorted(self.t, t0), np.searchsorted(self.t, t1, side="right")
        if b <= a:
            return np.nan
        return self.l[a:b].min() if side == 1 else self.h[a:b].max()

    def smt(self, s, minutes, L):
        """Покупка: основной символ снял свой минимум, а парный свой (в то же время) — нет."""
        w = np.timedelta64(minutes * L, "m")
        lvl = self._ext(s["t_lvl"] - w, s["t_lvl"] + w, s["side"])
        now = self._ext(s["t_x"] - np.timedelta64(2 * minutes, "m"), s["t_x"] + np.timedelta64(2 * minutes, "m"), s["side"])
        if not (np.isfinite(lvl) and np.isfinite(now)):
            return False
        return bool(now > lvl) if s["side"] == 1 else bool(now < lvl)


def levels(s, en, sl):
    """(вход, стоп) в реальных ценах или None."""
    d = s["side"]
    if en == "ob":
        if "ob_open" not in s:
            return None
        entry = s["ob_open"]
        zstop = s["ob_mt"] - d * 0.1 * K
    else:
        entry = s["fvg_top"]
        zstop = s["fvg_bot"] - d * 0.1 * K
    xstop = s["X"] - d * 0.2 * K
    stop = xstop if sl == "ext" else (zstop if d * (zstop - xstop) > 0 else xstop)
    if d * (s["close"] - entry) <= 0 or d * (entry - stop) <= 0:
        return None
    return entry, stop


def simulate(P, s, en, sl, ex):
    lv = levels(s, en, sl)
    if lv is None:
        return None
    entry, stop = lv
    d = s["side"]
    f0 = int(np.searchsorted(P.t, s["place"]))
    f1 = min(P.n, f0 + ORDER_MIN)
    if f0 >= f1:
        return None
    h, l = P.h[f0:f1], P.l[f0:f1]
    SPREAD = C.SPREAD
    if d == 1:
        fill = l + SPREAD <= entry
        dead = (l <= stop) | (h >= s["tgt"])
    else:
        fill = h >= entry
        dead = (h + SPREAD >= stop) | (l + SPREAD <= s["tgt"])
    kf = int(np.argmax(fill)) if fill.any() else -1
    kd = int(np.argmax(dead)) if dead.any() else -1
    if kf < 0 or (kd >= 0 and kd < kf):
        return None
    f = f0 + kf
    px = min(entry, P.o[f] + SPREAD) if d == 1 else max(entry, P.o[f])
    sd = max(d * (px - stop), C.MIN_STOP)
    if ex == "liq":
        rr = d * (s["tgt"] - px) / sd
        if rr < 2.0:
            return None
        ex = f"tp{min(np.floor(rr * 2) / 2, 10.0):.1f}"
    r, ie = C.exit_trade(P, f, d, px, sd, ex)
    return f, d, px, sd, r, ie, ex


def monkey_sims(mk, rows):
    acc = np.zeros(C.RUNS)
    for k, hr, d, sd, ex in rows:
        pool = mk.outcomes(int(k), int(d), sd, ex, "ict")
        same = pool[pool[:, 0] == hr, 1]
        if len(same) < 8:
            same = pool[:, 1]
        acc += same[mk.rng.integers(0, len(same), C.RUNS)]
    return acc / max(len(rows), 1)


def select(rows):
    """Одна позиция за раз, не больше PER_DAY сделок в день. rows: (минута входа, ..., индекс выхода)."""
    rows = sorted(rows, key=lambda r: r[0])
    out, busy, per = [], -1, {}
    for r in rows:
        day = r[-1]
        if r[0] <= busy or per.get(day, 0) >= PER_DAY:
            continue
        out.append(r); busy = r[6]; per[day] = per.get(day, 0) + 1
    return out


def load(path):
    P = FS.Path(path, start="2023-06-01")
    m1 = P.df.set_index("time")[["open", "high", "low", "close"]]
    return P, m1


def calibrate(P, m1, zones, calib_path, out_path=None):
    """Сверка со сделками автора: для каждой — ближайший по времени сетап той же стороны."""
    cal = pd.read_csv(calib_path, parse_dates=["utc"])
    allset = {tn: scan(m1[m1.index >= cal["utc"].min() - pd.Timedelta("3D")]
                       [lambda x: x.index <= cal["utc"].max() + pd.Timedelta("1D")], tm, zones)
              for tn, tm in TFS.items()}
    rows = []
    for _, a in cal.iterrows():
        f = int(np.searchsorted(P.t, a["utc"].to_datetime64()))
        bar = (P.l[f], P.h[f]) if f < P.n else (np.nan, np.nan)
        best = None
        for tn, ss in allset.items():
            for s in ss:
                if s["side"] != a["side"]:
                    continue
                dt = (pd.Timestamp(s["place"]) - a["utc"]).total_seconds() / 60
                if -45 <= dt <= 20 and (best is None or abs(dt) < abs(best[1])):
                    lv = {en: levels(s, en, "zone") for en in ENS}
                    best = (tn, dt, s, lv)
        r = dict(n=a["n"], utc=a["utc"], side=a["side"], entry=a["entry"],
                 our_low=bar[0], our_high=bar[1])
        if best:
            tn, dt, s, lv = best
            r.update(found=tn, dt_min=round(dt), htf=s["htf"],
                     ob=lv["ob"][0] if lv["ob"] else np.nan, fvg=lv["fvg"][0] if lv["fvg"] else np.nan)
        rows.append(r)
    df = pd.DataFrame(rows)
    if out_path:
        df.to_csv(out_path, index=False)
    print(df.to_string())
    fnd = df["found"].notna() if "found" in df else pd.Series(False, index=df.index)
    print(f"\nпримеров {len(df)}, найден сетап рядом по времени: {int(fnd.sum())}")
    if fnd.any():
        print(df[fnd]["found"].value_counts().to_string())
        print(f"из них в зоне старшего ТФ: {int(df[fnd]['htf'].sum())}")
    return df


def run_grid(P, m1, zones, rng, out=None, trades=None, partner=None, zs_out=None):
    st, _, _ = C.day_series(P, P.df)
    mk = C.Monkey(P, rng)
    res, zs, alltr = [], [], []
    global LIQ_L
    for (tn0, tm), lq in itertools.product(TFS.items(), LIQS):
        LIQ_L = lq
        tn = f"{tn0}|L{lq}"
        ss = scan(m1, tm, zones)
        for x in ss:
            x["smt"] = partner.smt(x, tm, lq) if partner is not None else False
        print(f"# {tn}: сетапов {len(ss)}, в зоне старшего ТФ {sum(s['htf'] for s in ss)}, "
              f"с SMT {sum(s['smt'] for s in ss)}", flush=True)
        sims = {}
        for en, sl, ex in itertools.product(ENS, SLS, EXITS):
            lst = []
            for s in ss:
                x = simulate(P, s, en, sl, ex)
                if x is not None:
                    lst.append((s, x))
            sims[(en, sl, ex)] = lst
        for htf, en, sl, ex, d1, smt in itertools.product(HTF, ENS, SLS, EXITS, D1S, SMTS):
            name = f"{tn}|{htf}|{en}|{sl}|{ex}|{d1}" + (f"|smt-{smt}" if partner is not None else "")
            rows = []
            for s, x in sims[(en, sl, ex)]:
                if htf == "on" and not s["htf"]:
                    continue
                if smt == "on" and not s["smt"]:
                    continue
                f = x[0]
                per = P.period[f]
                if per < 0 or per >= C.NP:
                    continue
                if d1 == "struct" and st[f] != s["side"]:
                    continue
                day = int(P.t[f].astype("datetime64[D]").astype(int))
                rows.append((f, per) + x[1:] + (day,))
            taken = select(rows)
            r = {"name": name, "n": len(taken)}
            if not taken:
                res.append(r)
                continue
            R = np.array([x[5] for x in taken])
            per = np.array([x[1] for x in taken])
            for k, (lab, _, _) in enumerate(FS.PERIODS):
                rk = R[per == k]
                r[f"n_{lab}"] = len(rk); r[f"R_{lab}"] = rk.mean() if len(rk) else np.nan
            gl = -R[R < 0].sum()
            eq = np.cumsum(R)
            r.update(mean=R.mean(), win=(R > 0).mean(), pf=R[R > 0].sum() / gl if gl > 0 else np.inf,
                     dd=float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq])),
                     sd_usd=float(np.median([x[4] for x in taken])), total=eq[-1])
            sm = monkey_sims(mk, [(x[1], P.hour[x[0]], x[2], x[4], x[7]) for x in taken])
            sdv = sm.std() if sm.std() > 0 else np.nan
            r.update(rnd=sm.mean(), p=float((sm >= R.mean()).mean()), z=(R.mean() - sm.mean()) / sdv)
            res.append(r); zs.append((sm - sm.mean()) / sdv)
            for x in taken:
                alltr.append(dict(combo=name, time=P.t[x[0]], side=x[2], entry=x[3], sd=x[4], R=x[5], ex=x[7]))
        print(f"# {tn}: готово", flush=True)
    zmax = np.nanmax(np.vstack(zs), axis=0)
    if zs_out:
        np.save(zs_out, zmax)          # максимум z случайных — для общей поправки по нескольким символам
    for r in res:
        if "z" in r and np.isfinite(r["z"]):
            r["p_max"] = float((zmax >= r["z"]).mean())
    df = pd.DataFrame(res)
    df["passed"] = [C.passed(r) for r in res]
    if out:
        df.sort_values("z", ascending=False).to_csv(out, index=False)
    if trades:
        pd.DataFrame(alltr).to_csv(trades, index=False)
    print(f"\nсочетаний {len(res)}, со сделками {len(zs)}, прошли {int(df['passed'].sum())}")
    print(f"максимум z случайных: медиана {np.median(zmax):.2f}, 90 % {np.quantile(zmax, 0.9):.2f}")
    for r in sorted([r for r in res if "z" in r and np.isfinite(r["z"])], key=lambda r: -r["z"])[:30]:
        print(C.line(r) + f" стоп~{r['sd_usd']:.2f}$" + ("  ПРОШЛО" if C.passed(r) else ""))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--calib-out", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--trades", default=None)
    ap.add_argument("--partner", default=None, help="минутки парного символа для SMT")
    ap.add_argument("--tfs", default="M1,M3,M5")
    ap.add_argument("--zs-out", default=None)
    args = ap.parse_args()
    global TFS, SMTS, K
    TFS = {k: v for k, v in TFS.items() if k in args.tfs.split(",")}
    head = open(args.bars).readline()
    if "XAU" not in os.path.basename(args.bars):
        # другой символ: спред — медиана с 2024, отступы и минимальный стоп — по цене (как other_symbols.py)
        point = float(head.strip().split("point=")[1])
        raw = pd.read_csv(args.bars, usecols=["time", "close", "spread"])
        price24 = raw.loc[raw.time.str.startswith("2024"), "close"].median()
        K = price24 / 2350.0
        C.SPREAD = float(raw.loc[raw.time >= "2024", "spread"].median() * point)
        C.MIN_STOP = 1.0 * K
        FS.SWAP_LONG = 0.0
        print(f"# масштаб K = {K:.6g}, спред {C.SPREAD:.6g}, минимальный стоп {C.MIN_STOP:.6g}, своп не учитывается")
    partner = Partner(args.partner) if args.partner else None
    if partner is not None:
        SMTS = ["off", "on"]
    P, m1 = load(args.bars)
    if P.t.max() >= np.datetime64("2026-10-16"):
        raise SystemExit("в данных остался холдаут")
    zones = Zones(m1)
    if args.calib:
        calibrate(P, m1, zones, args.calib, args.calib_out)
        return
    run_grid(P, m1, zones, np.random.default_rng(args.seed), args.out, args.trades, partner, args.zs_out)


if __name__ == "__main__":
    main()
