"""Пять пропущенных в первом проходе идей. docs/prereg/2026-12-31-missed-ideas.md.
    python3 tester/tools/author/missed.py --data ПАПКА_С_PKL --out ПАПКА --sym XAUUSD          # сделки одного рынка
    python3 tester/tools/author/missed.py --out ПАПКА --report                                  # сводка"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, os.path.dirname(__file__))
import bricks_scan as B, detect as DD  # noqa: E402
from analyze import p1, tstat  # noqa: E402

NAMES = {"R1": "приманка: второе снятие внутри импульса", "R2": "двойное снятие одного уровня", "R3": "старшая свеча CRT → слом внутри неё", "R4": "середина первых 15 минут Нью-Йорка", "R5": "середина большой свечи"}


def inducement(o, h, l, c, atr, wait=60):
    """После «снятие → слом» первый откат оставил минимум («приманка»); свеча уходит ниже него, но выше экстремума, и закрывается обратно выше. Вход по закрытию."""
    return _ind(o, h, l, c, atr, DD.pivots(l, 1), DD.pivots(-h, 1), DD.pivots(l, 2), wait)


@njit(cache=True)
def _ind(o, h, l, c, atr, pl, ph, P2, wait):
    n = len(o); out = []; x = -1; s = -1; j = -1; act = np.empty(4000, np.int64); na = 0
    for i in range(6, n):
        k = i - 3
        if P2[k]: act[na] = k; na += 1
        m = 0; hit = False
        for a in range(na):
            b = act[a]
            if i - b > 120: continue
            if l[i] < l[b]: hit = True; continue
            act[m] = b; m += 1
        na = m
        if s >= 0:                                        # слом был: ждём приманку и её снятие
            if l[i] <= l[x] or i - s > wait: x = -1; s = -1; j = -1
            else:
                if j >= 0 and l[i] < l[j]:
                    if c[i] > l[j]: out.append((i, 1, l[i] - .1 * atr[i])); x = -1; s = -1; j = -1; continue
                    j = -1; x = -1; s = -1; continue        # закрылись под приманкой — отмена
                if j < 0 and i - 1 > s and pl[i - 1]: j = i - 1      # первый подтверждённый минимум отката
                continue
        if hit and (x < 0 or l[i] < l[x]): x = i
        if x >= 0:
            if l[i] < l[x]: x = i
            if i - x > 40: x = -1; continue
            ml = -1
            for q in range(x - 1, max(x - 40, 1), -1):
                if ph[q]: ml = q; break
            if ml >= 0 and i > x and c[i] > h[ml]: s = i; j = -1
    return out


@njit(cache=True)
def twice(o, h, l, c, atr, P5):
    """Свинг-минимум (сила 5) снят с закрытием обратно; до 40 свечей спустя второе, более глубокое снятие, следующая свеча закрылась выше уровня. Вход по её закрытию."""
    n = len(o); out = []; act = np.empty(4000, np.int64); na = 0; lev = 0.; f = -1; low1 = 0.; g = -1
    for i in range(12, n):
        k = i - 6
        if P5[k]: act[na] = k; na += 1
        if g >= 0:                                         # вторая свеча была прошлой
            if c[i] > lev: out.append((i, 1, min(l[g], l[i]) - .1 * atr[i])); f = -1
            g = -1
        if f >= 0:
            if i - f > 40: f = -1
            elif l[i] < low1:
                g = i if i - f >= 2 else -1
                if g < 0: low1 = l[i]
                else: f = i; low1 = l[i]
        m = 0
        for a in range(na):
            b = act[a]
            if i - b > 120: continue
            if l[i] < l[b]:
                if f < 0 and c[i] > l[b]: f = i; lev = l[b]; low1 = l[i]
                continue
            act[m] = b; m += 1
        na = m
    return out


@njit(cache=True)
def bigmid(o, h, l, c, atr, wait):
    """Медвежья свеча не меньше 2 ATR; закрытие выше её середины не позже wait свечей; затем касание середины сверху — вход лимитом. Стоп — её минимум, цель — её максимум."""
    n = len(o); out = []
    for i in range(25, n - 2):
        if c[i] < o[i] and h[i] - l[i] >= 2 * atr[i - 1]:
            mid = (h[i] + l[i]) / 2; up = -1
            for q in range(i + 1, min(i + wait, n - 1) + 1):
                if l[q] < l[i]: break
                if up < 0:
                    if c[q] > mid: up = q
                    if h[q] >= h[i]: break
                    continue
                if h[q] >= h[i]: break
                if l[q] <= mid: out.append((up, q, mid, l[i], h[i])); break
    return out


def market(m, tf, rows, side, sym, rr):
    """rows: (свеча сигнала, 1, стоп в зеркальных ценах). Вход — первая минута после закрытия."""
    b = B.rs(m, tf); ti = m.index.to_numpy(); r = np.array([(q[0], q[2]) for q in rows]).reshape(-1, 2); t = b.index.to_numpy()[r[:, 0].astype(int)] + np.timedelta64(tf, "m"); f = np.searchsorted(ti, t); ok = (f < len(ti) - 1); f, t, S = f[ok], t[ok], side * r[ok, 1]
    good = ti[f] - t <= np.timedelta64(30, "m"); f, S = f[good], S[good]; sp = B.COST[sym]; o = m.open.to_numpy(float); e = o[f] + (sp if side == 1 else 0.); sd = np.maximum(side * (e - S), 4 * sp); keep = side * (e - S) > 0
    return pd.DataFrame(dict(f=f[keep], side=side, e=e[keep], sd=sd[keep], rr=float(rr)))


def finish(d, m, sym, rng, cap=1440):
    """исход и контроль: та же минута суток, та же сторона, стоп и RR, случайный день ±60"""
    px = [m[k].to_numpy(float) for k in ("open", "high", "low", "close")]; sp = B.COST[sym]; d = d.sort_values("f").reset_index(drop=True); d["R"], _ = B.mkt(*px, d.f.to_numpy(np.int64), d.side.to_numpy(np.int64), d.e.to_numpy(), d.sd.to_numpy(), d.rr.to_numpy(), cap, sp)
    key = m.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None).to_numpy(); tot = np.zeros(len(d)); cnt = np.zeros(len(d)); s = d.side.to_numpy(np.int64)
    for _ in range(6):
        want = key[d.f] + rng.integers(-60, 61, len(d)) * np.timedelta64(1, "D"); j = np.clip(np.searchsorted(key, want), 0, len(key) - 2); q = np.flatnonzero(np.abs(key[j] - want) <= np.timedelta64(10, "m")); j = j[q]
        R, _ = B.mkt(*px, j, s[q], px[0][j] + np.where(s[q] == 1, sp, 0.), d.sd.to_numpy()[q], d.rr.to_numpy()[q], cap, sp); tot[q] += R; cnt[q] += 1
    d["C"] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan); d["time"] = m.index[d.f]; d["sym"] = sym; return d


def limit(m, sym, side, t0, t1, e, S, T):
    """лимит между t0 и t1: минута исполнения; дальше исход считает finish с той же ценой"""
    ti = m.index.to_numpy(); sp = B.COST[sym]; h, l = m.high.to_numpy(float), m.low.to_numpy(float); a, z = np.searchsorted(ti, t0), np.searchsorted(ti, t1); out = []
    for i in range(len(e)):
        k = np.flatnonzero((l[a[i]:z[i]] + sp <= e[i]) if side == 1 else (h[a[i]:z[i]] >= e[i]))
        if len(k): sd = max(abs(e[i] - S[i]), 4 * sp); out.append((a[i] + k[0], side, e[i], sd, abs(T[i] - e[i]) / sd))
    return pd.DataFrame(out, columns="f side e sd rr".split())


def run(m, sym):
    rng = np.random.default_rng(20261231); res = []
    def add(name, tf, parts):
        d = pd.concat(parts, ignore_index=True)
        if len(d): d = finish(d, m, sym, rng); d["rule"] = name; d["tf"] = tf; res.append(d)
    for tf in (5, 15, 60):
        b = B.rs(m, tf); A = [b[k].to_numpy(float) for k in ("open", "high", "low", "close")]; atr = (b.high - b.low).rolling(20).mean().bfill().to_numpy(); p1_, p2_, p5_ = [], [], []
        for side in (1, -1):
            o, h, l, c = A if side == 1 else (-A[0], -A[2], -A[1], -A[3])
            p1_.append(market(m, tf, inducement(o, h, l, c, atr), side, sym, 4)); p2_.append(market(m, tf, twice(o, h, l, c, atr, DD.pivots(l, 5)), side, sym, 4))
            if tf >= 15:
                r = np.array(bigmid(o, h, l, c, atr, 24)).reshape(-1, 5); t = b.index.to_numpy(); u, q = r[:, 0].astype(int), r[:, 1].astype(int); p5_.append(limit(m, sym, side, t[u] + np.timedelta64(tf, "m"), t[q] + np.timedelta64(2 * tf, "m"), side * r[:, 2], side * r[:, 3], side * r[:, 4]))
        add("R1", tf, p1_); add("R2", tf, p2_)
        if tf >= 15: add("R5", tf, p5_)
    # R3: закрытая свеча 2 старшего ТФ сняла край свечи 1 и закрылась внутри неё; в свече 3 на младшем ТФ «снятие → слом», экстремум в тени свечи 2; цель — другой край свечи 1
    for w, tf in ((1440, 15), (240, 5)):
        H = B.rs(m, w); f, _ = B.features(m, tf, sym, None); k = np.searchsorted((H.index + pd.Timedelta(minutes=w)).to_numpy(), f.t_x.to_numpy(), side="right") - 1; k = np.clip(k, 1, None); hh, ll, oo, cc = (H[z].to_numpy() for z in ("high", "low", "open", "close")); X, e, side = f.X.to_numpy(), f.e.to_numpy(), f.side.to_numpy()
        up = (ll[k] < ll[k - 1]) & (cc[k] > ll[k - 1]) & (cc[k] < hh[k - 1]) & (hh[k] <= hh[k - 1]) & (X > ll[k]) & (X < np.minimum(oo[k], cc[k])); dn = (hh[k] > hh[k - 1]) & (cc[k] < hh[k - 1]) & (cc[k] > ll[k - 1]) & (ll[k] >= ll[k - 1]) & (X < hh[k]) & (X > np.maximum(oo[k], cc[k]))
        T = np.where(side == 1, hh[k - 1], ll[k - 1]); rr = side * (T - e) / f.sdx.to_numpy(); ok = np.where(side == 1, up, dn) & (rr >= 1.5); parts = []
        for s in (1, -1):
            q = ok & (side == s); g = f[q]; parts.append(limit(m, sym, s, g.t_st.to_numpy(), g.t_st.to_numpy() + np.timedelta64(60 * tf, "m"), e[q], e[q] - s * g.sdx.to_numpy(), T[q]))
        add("R3", tf, parts)
    # R4: первые 15 минут 09:30–09:45; вышли за край, вернулись к середине, другой край цел: вход у середины, стоп за другим краем, цель — край + 0.8 высоты; до 12:00
    ny = m.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); mn = ny.hour * 60 + ny.minute; h, l = m.high.to_numpy(float), m.low.to_numpy(float); d_ = ny.normalize().to_numpy(); w = np.flatnonzero((mn >= 570) & (mn < 720)); out = []; sp = B.COST[sym]
    for _, ix in pd.Series(w).groupby(d_[w]):
        ix = ix.to_numpy(); a = ix[mn[ix] < 585]; r = ix[mn[ix] >= 585]
        if len(a) < 12 or len(r) < 60: continue
        hi, lo = h[a].max(), l[a].min(); mid = (hi + lo) / 2; up = np.flatnonzero(h[r] > hi); dn = np.flatnonzero(l[r] < lo); u, v = up[0] if len(up) else 999, dn[0] if len(dn) else 999
        if u == v: continue
        s = 1 if u < v else -1; z = r[min(u, v) + 1:]; k = np.flatnonzero((l[z] + sp <= mid) if s == 1 else (h[z] >= mid)); 
        if len(k): sd = max((hi - lo) / 2, 4 * sp); out.append((z[k[0]], s, mid, sd, (hi - lo) * 1.3 / sd))
    add("R4", 1, [pd.DataFrame(out, columns="f side e sd rr".split())]); return pd.concat(res, ignore_index=True)


def report(d):
    A = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{d}/missed_*.pkl"))], ignore_index=True); A["y"] = A.time.dt.year; A["mo"] = A.y * 12 + A.time.dt.month; G = list(A.groupby(["rule", "tf"])); print("рынки", sorted(A.sym.unique()), "ячеек", len(G), f"порог p {.05 / len(G):.4f}")
    for (r, tf), q in G:
        m, _, n = tstat(q.R, q.mo); dd, t, _ = tstat(q.R - q.C, q.mo); y = q.groupby("y").R.sum(); s = q.groupby("sym").R.mean(); a, b = q.R[q.y < 2023].mean(), q.R[q.y >= 2023].mean(); ok = m > 0 and p1(t) <= .05 / len(G) and a > 0 and b > 0 and (y > 0).sum() >= 7 and (s > 0).mean() >= .6
        print(f"{r} M{tf:<3d} {NAMES[r]:42s} n={n:6d} R {m:+.3f} ({a:+.3f} / {b:+.3f}) над контролем {dd:+.3f} t {t:+.1f} p {p1(t):.4f} | лет {(y > 0).sum()} из {len(y)}, рынков {(s > 0).sum()} из {len(s)} | {'ПРИНЯТА' if ok else 'нет'} | золото {s.get('XAUUSD', np.nan):+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", required=True); ap.add_argument("--sym"); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
    if a.report: report(a.out)
    else:
        m = pd.read_pickle(f"{a.data}/{a.sym}.pkl"); assert m.index.max() < B.HOLD; r = run(m, a.sym); r.to_pickle(f"{a.out}/missed_{a.sym}.pkl"); print(a.sym, r.groupby(["rule", "tf"]).size().to_dict())
