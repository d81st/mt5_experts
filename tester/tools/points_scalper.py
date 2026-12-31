"""Робот «Points Scalper» из роликов владельца на настоящих тиках Exness 2026 — docs/prereg/2026-12-29-reversal-entry-and-scalper.md.

    python3 tester/tools/points_scalper.py --ticks DIR --calib trades.pkl     (сверка механики со сделками из видео, прибыль не печатается)
    python3 tester/tools/points_scalper.py --ticks DIR [--selftest]
DIR — tMM.npz (t мс, b, a) из выпуска data-ticks-XAUUSDm-2026-v1; тики с 2026-10-16 отброшены при сборке.
"""
import argparse
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

GAP, SL, LIFE = 1., 1., 60_000            # отступ ордеров, стоп, срок жизни пары в мс — прочитано с кадров
TRAIL = .2                                # отступ подтягиваемого стопа; выбран сверкой механики (--calib)
CUT = pd.Timestamp("2026-10-16").value // 10 ** 6
MODES = {  # спред (0 — как в тиках), комиссия на унцию за круг, исполнение по уровню, задержка мс
    "идеал: спред 0.08, комиссия, исполнение точно по цене": (.08, .044, True, 0),
    "то же, исполнение по тику, без задержки": (.08, .044, False, 0),
    "то же, задержка 100 мс": (.08, .044, False, 100),
    "Exness: спред из тиков, без задержки": (0., 0., False, 0),
    "Exness: спред из тиков, задержка 100 мс": (0., 0., False, 100),
    "Exness: спред из тиков, задержка 300 мс": (0., 0., False, 300)}


@njit(cache=False)
def sim(t, b, a, on, ideal, lag, gap, sl, trail, life):
    """Пара стоп-ордеров; сработал один — второй снят; стоп идёт за ценой по тикам, дошедшим до робота с задержкой."""
    out = []; n = len(t); st = 0; ready = 0; up = dn = 0.; born = 0; d = 0; e = s = 0.; j = 0; t0 = 0
    for i in range(n):
        if st == 1 and (t[i] - born > life or not on[i]):
            st = 0; ready = t[i] + lag
        if st == 0:
            if on[i] and t[i] >= ready:
                up = a[i] + gap; dn = b[i] - gap; born = t[i]; st = 1
            continue
        if st == 1:
            if a[i] >= up:
                d = 1; e = up if ideal else a[i]
            elif b[i] <= dn:
                d = -1; e = dn if ideal else b[i]
            else:
                continue
            st = 2; s = e - d * sl; t0 = t[i]; j = i; continue
        while j <= i - (0 if lag == 0 else 1) and t[j] + lag <= t[i] and j < i:      # тики, которые робот уже увидел: он двигает стоп
            x = b[j] if d == 1 else a[j]
            if d * (x - e) > trail and d * (x - d * trail - s) > 0:
                s = x - d * trail
            j += 1
        x = b[i] if d == 1 else a[i]
        if d * (x - s) <= 0:
            c = s if ideal else x; out.append((t0, t[i], d, e, c, d * (c - e))); st = 0; ready = t[i] + lag
    return out


def load(p, m):
    z = np.load(f"{p}/t{m:02d}.npz"); assert z["t"].max() < CUT; return z["t"], z["b"], z["a"]


def quotes(b, a, spr):
    if not spr:
        return b, a
    m = (a + b) / 2; return m - spr / 2, m + spr / 2


def hours(t, lo=7, hi=17):
    h = (t // 3_600_000) % 24; return (h >= lo) & (h < hi)                # 10:00–20:00 по часам видео (UTC+3)


def frame(r):
    return pd.DataFrame(r, columns=["t0", "t1", "d", "e", "c", "g"]).astype(dict(t0="int64", t1="int64", d=int))


def calib(p, path):
    v = pd.read_pickle(path); v = v[(v.t < "2026-10-16") & (v.p.abs() < 40)]; v["ms"] = v.t.to_numpy().astype("datetime64[ms]").astype("int64") - 3 * 3_600_000; g = v.p / 5
    gap = v.groupby("v").ms.diff() / 1000; print(f"видео: сделок {len(v)}, полный стоп {(g <= -.999).mean():.3f}, точно −1.00 среди стопов {(g[g <= -.999] >= -1.001).mean():.3f}, средний плюс {g[g > -.9].mean():.3f}, медиана плюса {g[g > -.9].median():.2f}, пауза между закрытиями, с: {gap.quantile([.25, .5, .75]).round(0).tolist()}")
    for tr in (.1, .15, .2, .25, .3):
        for life in (60_000, 10 ** 9):
            o = []
            for m in (8, 9, 10):
                t, b, a = load(p, m); b, a = quotes(b, a, .08); w = np.zeros(len(t), bool); w_ = v[pd.to_datetime(v.ms, unit="ms").dt.month == m].groupby("v").ms.agg(["min", "max"])
                for lo, hi in w_.itertuples(index=False):
                    w |= (t >= lo) & (t <= hi)
                o.append(frame(sim(t, b, a, w, True, 0, GAP, SL, tr, life)))
            o = pd.concat(o); q = o.t1.diff() / 1000; q = q[(q > 0) & (q < 3600)]; print(f"  стоп за ценой {tr:.2f}, пара живёт {'минуту' if life < 10 ** 9 else 'без срока'}: сделок {len(o)}, полный стоп {(o.g <= -.999).mean():.3f}, средний плюс {o.g[o.g > -.9].mean():.3f}, медиана {o.g[o.g > -.9].median():.2f}, пауза {q.quantile([.25, .5, .75]).round(0).tolist()}")


def month(x):
    p, m, life = x; t, b, a = load(p, m); on = {"часы видео": hours(t), "сутки": np.ones(len(t), bool)}; r = []
    for n, (spr, com, ideal, lag) in MODES.items():
        B, A = quotes(b, a, spr)
        for hn, w in on.items():
            o = frame(sim(t, B, A, w, ideal, lag, GAP, SL, TRAIL, life)); g = o.g - com; day = o.t1 // 86_400_000
            r.append(dict(mode=n, hours=hn, m=m, n=len(o), net=g.sum(), gross=o.g.sum(), win=(g > 0).sum(), stop=(o.g <= -.999).sum(), exact=((o.g <= -.999) & (o.g >= -1.0011)).sum(), worst=o.g.min(), days=day.nunique(), dplus=(g.groupby(day).sum() > 0).sum(), sq=((g.groupby(day).sum()) ** 2).sum()))
    return r


def selftest(p):
    """Простая запись того же правила на куске тиков: сделки должны совпасть."""
    t, b, a = load(p, 9); k = slice(400_000, 520_000); t, b, a = t[k], b[k], a[k]; tot = 0
    for ideal, lag in ((True, 0), (False, 0), (False, 100)):
        x = sim(t, b, a, np.ones(len(t), bool), ideal, lag, GAP, SL, TRAIL, LIFE); y = []; i = 0; n = len(t); ready = 0
        while i < n:
            if t[i] < ready:
                i += 1; continue
            up, dn, born = a[i] + GAP, b[i] - GAP, t[i]; k = i + 1
            while k < n and t[k] - born <= LIFE and a[k] < up and b[k] > dn:
                k += 1
            if k >= n:
                break
            if t[k] - born > LIFE:
                ready = t[k] + lag; i = k; continue
            d = 1 if a[k] >= up else -1; e = (up if d == 1 else dn) if ideal else (a[k] if d == 1 else b[k]); q = b if d == 1 else a; f = k; k += 1; s = e - d * SL
            while k < n:
                seen = q[f:k][t[f:k] + lag <= t[k]]
                if len(seen):
                    best = d * max(d * seen)
                    if d * (best - e) > TRAIL:
                        s = d * max(d * (e - d * SL), d * (best - d * TRAIL))
                if d * (q[k] - s) <= 0:
                    break
                k += 1
            if k >= n:
                break
            c = s if ideal else q[k]; y.append((t[f], t[k], d, e, c, d * (c - e))); ready = t[k] + lag; i = k + 1
        assert len(x) == len(y) and np.allclose(np.array(x, float), np.array(y, float)), (len(x), len(y)); tot += len(x)
    print(f"selftest OK: {tot} сделок совпали с простой записью правила")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ticks", required=True); ap.add_argument("--calib"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--life", type=int, default=LIFE, help="срок жизни пары, мс; 0 — без срока (правка 2026-12-31)"); a = ap.parse_args()
    if a.calib:
        return calib(a.ticks, a.calib)
    if a.selftest:
        return selftest(a.ticks)
    with Pool(3) as p:
        d = pd.DataFrame([x for r in p.map(month, [(a.ticks, m, a.life or 10 ** 15) for m in range(1, 11)], chunksize=1) for x in r])
    d.to_csv("tester/results/pattern-data/points-scalper" + ("" if a.life == LIFE else "-nolimit") + ".csv", index=False)
    for (n, h), g in d.groupby(["mode", "hours"], sort=False):
        s = g.sum(numeric_only=True); print(f"{n} | {h}: сделок {s.n:.0f}, на унцию до комиссии {s.gross / s.n:+.3f}, итог на сделку {s.net / s.n:+.3f} USD, итог {s.net:+.0f} USD/унц., в плюсе {s.win / s.n:.0%}, стопов {s.stop / s.n:.0%} (точно −1.00: {s.exact / max(s.stop, 1):.0%}), худшая {g.worst.min():.1f}, дней в плюсе {s.dplus:.0f} из {s.days:.0f}, месяцев {(g.net > 0).sum()} из {len(g)} | " + " ".join(f"{x:+.0f}" for x in g.net))


if __name__ == "__main__":
    main()
