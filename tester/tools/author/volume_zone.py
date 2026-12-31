"""Зона объёма: возврат внутрь, форма профиля дня, нетронутый POC. docs/prereg/2026-12-31-volume-zone.md.
    python3 tester/tools/author/volume_zone.py --data ПАПКА_С_PKL --out ПАПКА --sym XAUUSD [--count]     # минутки с колонкой tv (число тиков)
    python3 tester/tools/author/volume_zone.py --out ПАПКА --report                                       # сводка, один раз"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import bricks_scan as B  # noqa: E402
from analyze import p1, tstat  # noqa: E402
from last_three import clock, finish  # noqa: E402

NAMES = {"V1 M15": "открылись снаружи, M15 закрылась в зоне → другой край", "V1 H1": "то же, H1", "V2 M15": "вышли из зоны и вернулись, M15 → другой край", "V2 H1": "то же, H1",
         "F1": "P/b: выход из зоны в сторону формы", "F2": "D: выход из зоны в любую сторону", "F3": "P/b: вход от POC в сторону формы", "F4": "P/b: провал в хвост, первая свеча назад → POC", "F5": "D: от края зоны к POC", "F6": "зоны падали три дня, вчера P → ретест края",
         "N1": "нетронутый POC как магнит, цель и стоп равны", "N2": "нетронутый POC, лимит на первом касании", "N3": "нетронутый POC, M15 закрылась назад", "T1": "тупой край дня как магнит"}
LIFE = 60                                                    # нетронутый POC живёт 60 торговых дней


def profile(lo, hi, w, step):
    """тики минуты поровну по ступеням её хода; зона 70 % от главной ступени к соседней с большим объёмом (как tester/tools/value_area.py). Низ, POC, верх зоны и тупые края (верх, низ)"""
    a, b = np.floor(lo / step).astype(np.int64), np.floor(hi / step).astype(np.int64); m = a.min(); n = b.max() - m + 2; k = w / (b - a + 1); v = np.zeros(n); np.add.at(v, a - m, k); np.add.at(v, b - m + 1, -k); v = np.cumsum(v)[:-1]
    c = int(v.argmax()); i = j = c; s = v[c]; tot = v.sum()
    while s < .7 * tot:
        dn, up = (v[i - 1] if i > 0 else -1.), (v[j + 1] if j + 1 < len(v) else -1.)
        if up >= dn: j += 1; s += up
        else: i -= 1; s += dn
    z = v.mean(); return (i + m) * step, (c + m + .5) * step, (j + m + 1) * step, v[-3:].mean() >= .5 * z, v[:3].mean() >= .5 * z


def run(m, sym, count=False):
    rng = np.random.default_rng(20261231); sp = B.COST[sym]; o, h, l, c, tv = (m[k].to_numpy(float) for k in ("open", "high", "low", "close", "tv")); ti = m.index.to_numpy(); ny, td = clock(m); td = td.to_numpy(); mn = (ny.hour * 60 + ny.minute).to_numpy()
    a0 = np.r_[0, np.flatnonzero(td[1:] != td[:-1]) + 1]; a1 = np.r_[a0[1:], len(m)]; days = td[a0]; n = len(days); H1 = B.rs(m, 60); ar = (H1.high - H1.low).rolling(24).mean().to_numpy(); hk = np.searchsorted((H1.index + pd.Timedelta("1h")).to_numpy(), ti[a0], side="right") - 1; A = np.where(hk >= 24, ar[np.clip(hk, 0, None)], np.nan)      # ATR H1, известный к началу дня
    P = np.full((n, 3), np.nan); R = np.full((n, 2), np.nan); blunt = np.zeros((n, 2), bool); shape = np.zeros(n, int)
    for q in range(n - 1):                                    # профиль дня q готов к началу дня q+1 и меряется его ATR
        z = slice(a0[q], a1[q])
        if a1[q] - a0[q] < 1000 or not A[q + 1] > 0: continue
        v0, p, v1, bu, bd = profile(l[z], h[z], np.maximum(tv[z], 1.), .1 * A[q + 1]); hi, lo = h[z].max(), l[z].min(); P[q] = v0, p, v1; R[q] = lo, hi; blunt[q] = bu, bd; r = (p - lo) / (hi - lo); shape[q] = 1 if r >= 2 / 3 else -1 if r <= 1 / 3 else 0
    BR = {}
    for tf in (15, 60):
        b = B.rs(m, tf); t = b.index.to_numpy(); e = t + np.timedelta64(tf, "m"); BR[tf] = [b[k].to_numpy(float) for k in ("open", "high", "low", "close")] + [np.searchsorted(ti, e), np.searchsorted(t, ti[a0]), np.r_[np.searchsorted(t, ti[a0[1:]]), len(b)]]
    out = []; N = len(m)
    def put(rule, f, s, S, T, cap, atr, rr=None):
        """вход по рынку на первой минуте после закрытия свечи; S и T — цены, rr — цель в стопах"""
        if f >= N - 1 or f < 1 or ti[f] - ti[f - 1] > np.timedelta64(30, "m"): return
        e = o[f] + (sp if s == 1 else 0.); sd = max(s * (e - S), 4 * sp); r = rr if rr else s * (T - e) / sd
        if s * (e - S) > 0 and r >= 1: out.append((rule, f, f + cap, s, e, sd, r))
    def lim(rule, f, s, e, sd, rr, cap):
        """лимит; если минута открылась уже за ценой, исполнение по открытию"""
        e = min(e, o[f] + sp) if s == 1 else max(e, o[f]); out.append((rule, f, f + cap, s, e, max(sd, 4 * sp), rr))
    naked = []                                                # [цена, день, торговался ли как магнит]
    for q in range(1, n):
        a, b, at = a0[q], a1[q], A[q]
        if not at > 0: continue
        ok = np.isfinite(P[q - 1, 0]) and days[q] - days[q - 1] <= np.timedelta64(4, "D"); x = o[a]
        if ok:
            v0, poc, v1 = P[q - 1]; lo, hi = R[q - 1]; sh = shape[q - 1]
            for tf, nm in ((15, "M15"), (60, "H1")):          # V: возврат в зону
                bo, bh, bl, bc, bf, u, w = BR[tf]; u, w = u[q], w[q]; side = 0
                if x > v1 or x < v0:
                    s = -1 if x > v1 else 1
                    for i in range(u, w):
                        if v0 < bc[i] < v1: E = bh[u:i + 1].max() if s == -1 else bl[u:i + 1].min(); put("V1 " + nm, bf[i], s, E - s * .1 * at, v0 if s == -1 else v1, 1440, at); break
                        if s * (bc[i] - (v1 if s == 1 else v0)) > 0: break
                else:
                    for i in range(u, w):
                        k = 1 if bc[i] > v1 else -1 if bc[i] < v0 else 0
                        if not side and k: side = k; i0 = i
                        elif side and k == -side: break
                        elif side and k == 0: s = -side; E = bh[i0:i + 1].max() if s == -1 else bl[i0:i + 1].min(); put("V2 " + nm, bf[i], s, E - s * .1 * at, v0 if s == -1 else v1, 1440, at); break
            bo, bh, bl, bc, bf, u, w = BR[60]; u, w = u[q], w[q]
            if v0 <= x <= v1:                                 # F1, F2: выход из зоны, первая H1 за краем
                for i in range(u, w):
                    s = 1 if bc[i] > v1 else -1 if bc[i] < v0 else 0
                    if s:
                        if sh == 0 or sh == s: f = bf[i]; put("F2" if sh == 0 else "F1", f, s, (o[f] if f < N else x) - s * at, 0., 1440, at, 99.)
                        break
            if sh and sh * (x - poc) > 0:                     # F3: лимит у POC
                k = np.flatnonzero((l[a:b] + sp <= poc) if sh == 1 else (h[a:b] >= poc))
                if len(k): lim("F3", a + k[0], sh, poc, at, 3., 1440)
            bo, bh, bl, bc, bf, u, w = BR[15]; u, w = u[q], w[q]
            if sh:                                            # F4: хвост вчерашнего профиля; ниже вчерашнего края — отмена
                edge, end = (v0, lo) if sh == 1 else (v1, hi); mid = (edge + end) / 2; hit = False
                if sh * (x - mid) > 0:
                    for i in range(u, w):
                        y = bl[i] if sh == 1 else bh[i]
                        if sh * (y - end) < 0: break
                        hit |= sh * (y - mid) <= 0
                        if hit and sh * (bc[i] - bo[i]) > 0: E = bl[u:i + 1].min() if sh == 1 else bh[u:i + 1].max(); put("F4", bf[i], sh, E - sh * .1 * at, poc, 1440, at); break
            elif v0 <= x <= v1:                               # F5
                for i in range(u, w):
                    if bc[i] > v1 or bc[i] < v0: break
                    s = 1 if bl[i] <= v0 else -1 if bh[i] >= v1 else 0
                    if s: put("F5", bf[i], s, (bl[i] if s == 1 else bh[i]) - s * .1 * at, poc, 1440, at); break
            if q >= 4 and sh and np.isfinite(P[q - 4:q, 0]).all():    # F6: три зоны подряд против формы, POC больше не сдвигается
                z = (P[q - 4:q - 1, 0] + P[q - 4:q - 1, 2]) / 2; g = v1 if sh == 1 else v0
                if sh * (z[1] - z[0]) < 0 and sh * (z[2] - z[1]) < 0 and sh * (poc - P[q - 2, 1]) >= 0 and sh * (x - g) > 0:
                    for i in range(u, w):
                        if sh * (bc[i] - g) < 0: break
                        y = bl[i] if sh == 1 else bh[i]
                        if sh * (y - g) <= 0: put("F6", bf[i], sh, y - sh * .1 * at, 0., 1440, at, 3.); break
        k0 = np.flatnonzero(mn[a:b] < 60); f0 = a + k0[0] if len(k0) else -1      # первая минута после 00:00
        if ok and f0 > 0:                                     # T1: ближний тупой край вчерашнего дня, ещё не снятый
            y = o[f0]; C = [(abs(L - y), s, L) for L, s, z in ((hi, 1, blunt[q - 1, 0]), (lo, -1, blunt[q - 1, 1])) if z and (h[a:f0].max(initial=-np.inf) < L if s == 1 else l[a:f0].min(initial=np.inf) > L) and .5 * at <= s * (L - y) <= 6 * at]
            if C: _, s, L = min(C); e = y + (sp if s == 1 else 0.); T = L + s * .1 * at; d = s * (T - e); put("T1", f0, s, e - s * d, T, 1440, at)
        old = [z for z in naked if z[1] <= q - 2 and q - z[1] <= LIFE]
        if f0 > 0 and old:                                    # N1: ближний нетронутый, один раз на уровень
            y = o[f0]; C = [z for z in old if not z[2] and 2 * at <= abs(z[0] - y) <= 10 * at and not (l[a:f0].min(initial=np.inf) <= z[0] <= h[a:f0].max(initial=-np.inf))]
            if C: z = min(C, key=lambda z: abs(z[0] - y)); z[2] = True; s = 1 if z[0] > y else -1; e = y + (sp if s == 1 else 0.); put("N1", f0, s, e - s * abs(z[0] - e), z[0] + s * 1e-9, 7200, at, 1.)
        keep = []; bo, bh, bl, bc, bf, u, w = BR[15]; u, w = u[q], w[q]
        for z in naked:
            if q - z[1] > LIFE: continue
            L = z[0]; s = 1 if x > L else -1; k = np.flatnonzero(l[a:b] <= L) if s == 1 else np.flatnonzero(h[a:b] >= L)
            if not len(k): keep.append(z); continue
            if z[1] > q - 2: continue
            g = np.flatnonzero(l[a:b] + sp <= L) if s == 1 else k
            if len(g) and g[0] + a > a: lim("N2", a + g[0], s, L, at, 3., 1440)
            i = np.searchsorted(bf[u:w], a + k[0], side="right") + u
            if i < w and s * (bc[i] - L) > 0: put("N3", bf[i], s, (bl[i] if s == 1 else bh[i]) - s * .1 * at, 0., 1440, at, 3.)
        naked = keep
        if np.isfinite(P[q, 1]) and q < n - 1: naked.append([P[q, 1], q, False])
    D = pd.DataFrame(out, columns="rule f end side e sd rr".split())
    if count: return D, shape, blunt, P, A
    return pd.concat([finish(g.drop(columns="rule"), m, sym, rng, r == "N1", True).assign(rule=r) for r, g in D.groupby("rule")], ignore_index=True)


def report(d):
    A = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{d}/vz_*.pkl"))], ignore_index=True); A["y"] = A.time.dt.year; A["mo"] = A.y * 12 + A.time.dt.month; N = len(NAMES) - 1; print("рынки", sorted(A.sym.unique()), f"проверок {N}, порог p {.05 / N:.4f}")
    for r, nm in NAMES.items():
        q = A[A.rule == r]; m, _, n = tstat(q.R, q.mo); dd, t, _ = tstat(q.R - q.C, q.mo); y = q.groupby("y").R.sum(); s = q.groupby("sym").R.mean(); a, b = q.R[q.y < 2023].mean(), q.R[q.y >= 2023].mean(); ok = m > 0 and p1(t) <= .05 / N and a > 0 and b > 0 and (y > 0).sum() >= 7 and (s > 0).mean() >= .6
        win = f" цель {(q.R > .9).mean():.0%}" if r in ("N1", "T1") else ""; print(f"{r:7s}{nm:56s} n={n:6d} RR {q.rr.median():.1f} R {m:+.3f} ({a:+.3f} / {b:+.3f}) над контролем {dd:+.3f} t {t:+.1f} p {p1(t):.4f} | лет {(y > 0).sum()} из {len(y)}, рынков {(s > 0).sum()} из {len(s)} | {'без приговора' if r == 'F6' else 'ПРИНЯТА' if ok else 'нет'} | золото {s.get('XAUUSD', np.nan):+.3f}{win}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--sym"); ap.add_argument("--report", action="store_true"); ap.add_argument("--count", action="store_true"); a = ap.parse_args()
    if a.report: report(a.out)
    else:
        m = pd.read_pickle(f"{a.data}/{a.sym}.pkl"); assert m.index.max() < B.HOLD, "в файле холдаут"
        if a.count: D, sh, bl, P, A = run(m, a.sym, True); g = np.isfinite(P[:, 0]); print(a.sym, "дней", g.sum(), "P/D/b", [round((sh[g] == k).mean(), 2) for k in (1, 0, -1)], "тупой верх/низ", bl[g].mean(0).round(2).tolist(), "зона, ATR", np.nanmedian((P[:-1, 2] - P[:-1, 0]) / A[1:]).round(2), D.groupby("rule").size().to_dict())
        else: r = run(m, a.sym); r.to_pickle(f"{a.out}/vz_{a.sym}.pkl"); print(a.sym, r.groupby("rule").size().to_dict())
