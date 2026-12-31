"""Три последние идеи: цели по проекции хода, расхождение золота и серебра, четверти месяца. docs/prereg/2026-12-31-last-three.md.
    python3 tester/tools/author/last_three.py --data ПАПКА_С_PKL --out ПАПКА --sym XAUUSD      # сделки одного рынка (в папке нужны и пары рынка)
    python3 tester/tools/author/last_three.py --out ПАПКА --report                              # сводка, один раз"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, os.path.dirname(__file__))
import bricks_scan as B  # noqa: E402
from analyze import p1, tstat  # noqa: E402

PAIR = {"XAUUSD": "XAGUSD", "XAGUSD": "XAUUSD", "EURUSD": "GBPUSD", "GBPUSD": "EURUSD", "AUDUSD": "NZDUSD", "NZDUSD": "AUDUSD", "US500": "USTEC", "USTEC": "US500"}
K = (1., 2., 2.5); CAP = {5: 1440, 15: 1440, 60: 4320}; SWAP = 1e-4                    # своп: 0.01 % цены за ночь, одинаково в обе стороны
CELLS = [("P", t, k) for t in (5, 15, 60) for k in K] + [("S1", t, 0.) for t in (5, 15, 60)] + [("S2", t, 0.) for t in (5, 15, 60)] + [(f"M{i}", 240, 0.) for i in (1, 2, 3, 4)]
NAMES = {"P": "цель — проекция последней ноги", "S1": "золото сняло, серебро нет: золото", "S2": "серебро сняло, золото нет: золото", "M1": "неделя 2 сняла край недели 1", "M2": "неделя 4 сняла край недели 3", "M3": "то же, что M1, через открытие недели 2", "M4": "то же, что M2, пара не подтвердила"}


@njit(cache=True)
def trade(o, h, l, c, day, f, end, side, e, sd, rr, sp, sw):
    """Стоп раньше цели в одной минуте; своп за каждую смену торгового дня (17:00 Нью-Йорка)."""
    R = np.zeros(len(f))
    for i in range(len(f)):
        s = side[i]; S = e[i] - s * sd[i]; T = e[i] + s * rr[i] * sd[i]; z = min(end[i], len(o) - 1); r = np.nan; k = f[i]
        while k <= z:
            if s == 1: st = l[k] <= S; tp = h[k] >= T
            else: st = h[k] + sp >= S; tp = l[k] + sp <= T
            if st:
                px = S if k == f[i] else (min(o[k], S) if s == 1 else max(o[k] + sp, S)); r = s * (px - e[i]) / sd[i]; break
            if tp: r = rr[i]; break
            k += 1
        if np.isnan(r): k = z; r = s * (c[z] + (0. if s == 1 else sp) - e[i]) / sd[i]
        R[i] = r - sw * e[i] * (day[k] - day[f[i]]) / sd[i]
    return R


def clock(m):
    ny = m.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None); return ny, (ny + pd.Timedelta("7h")).normalize()


def finish(d, m, sym, rng, weekly=False, ahead=False):
    """ahead — контроль только из будущих дней (прошлые уже отобраны стороной сигнала). Исход и контроль: та же минута суток, сторона, стоп и RR в случайный день ±60; у недельных правил — тот же день недели, сдвиг 1–8 недель"""
    px = [m[k].to_numpy(float) for k in ("open", "high", "low", "close")]; sp = B.COST[sym]; ny, td = clock(m); day = ((td - td[0]) / pd.Timedelta("1D")).to_numpy().astype(np.int64); key = ny.to_numpy(); d = d.sort_values("f").reset_index(drop=True); f, z, s = (d[k].to_numpy(np.int64) for k in ("f", "end", "side")); sd, rr = d.sd.to_numpy(), d.rr.to_numpy()
    d["R"] = trade(*px, day, f, z, s, d.e.to_numpy(), sd, rr, sp, SWAP); tot = np.zeros(len(d)); cnt = np.zeros(len(d)); dur = key[np.minimum(z, len(key) - 1)] - key[f]
    for _ in range(12 if weekly else 6):
        sh = 7 * rng.integers(1, 9, len(d)) * (1 if ahead else rng.choice([-1, 1], len(d))) if weekly else rng.integers(1 if ahead else -60, 61, len(d)); want = key[f] + sh * np.timedelta64(1, "D"); j = np.clip(np.searchsorted(key, want), 0, len(key) - 2); q = np.flatnonzero(np.abs(key[j] - want) <= np.timedelta64(10, "m")); j = j[q]
        zz = np.searchsorted(key, key[j] + dur[q]) if weekly else j + (z - f)[q]
        tot[q] += trade(*px, day, j, zz, s[q], px[0][j] + np.where(s[q] == 1, sp, 0.), sd[q], rr[q], sp, SWAP); cnt[q] += 1
    d["C"] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan); d["time"] = m.index[f]; d["sym"] = sym; return d


@njit(cache=True)
def fill(l, h, a, z, side, e, sp):
    r = np.full(len(e), -1)
    for i in range(len(e)):
        for k in range(a[i], min(z[i], len(l))):
            if (l[k] + sp <= e[i]) if side[i] == 1 else (h[k] >= e[i]): r[i] = k; break
    return r


def limits(m, sym, f, tf, stop, rr, cap):
    """заявка на цене e со времени t_st, 60 свечей; стоп и цель в долях стопа"""
    ti = m.index.to_numpy(); sp = B.COST[sym]; side = f.side.to_numpy(np.int64); t = f.t_st.to_numpy(); a = np.searchsorted(ti, t); z = np.searchsorted(ti, t + np.timedelta64(60 * tf, "m"))
    k = fill(m.low.to_numpy(float), m.high.to_numpy(float), a, z, side, f.e.to_numpy(float), sp); ok = (k >= 0) & (rr >= 1); return pd.DataFrame(dict(f=k, end=k + cap, side=side, e=f.e.to_numpy(float), sd=stop, rr=rr))[ok]


@njit(cache=True)
def extent(h, l, f, side, mss, leg, cap):
    """докуда дошёл ход после слома, в ногах от уровня 0, пока цена не откатила на целую ногу"""
    r = np.full(len(f), np.nan)
    for i in range(len(f)):
        s = side[i]; b = -1e18
        for k in range(f[i], min(f[i] + cap, len(h))):
            u = h[k] if s == 1 else -l[k]; d = l[k] if s == 1 else -h[k]; z = s * mss[i]
            if u > b: b = u
            if b - d >= leg[i]: r[i] = (b - z) / leg[i]; break
    return r


def weeks(m):
    """свечи по 4 часа торгового дня: неделя (понедельник), номер недели в месяце от первого понедельника, цены, последняя минута"""
    ny, td = clock(m); w = td - pd.to_timedelta(td.dayofweek, unit="D"); b4 = (ny + pd.Timedelta("7h")).hour // 4; g = pd.DataFrame(dict(w=w, d=td, b=b4, o=m.open.to_numpy(float), h=m.high.to_numpy(float), l=m.low.to_numpy(float), c=m.close.to_numpy(float), i=np.arange(len(m)))).groupby(["w", "d", "b"], sort=True)
    q = pd.concat([g.o.first(), g.h.max(), g.l.min(), g.c.last(), g.i.max(), g.i.min().rename("i0")], axis=1).reset_index(); q["q"] = (q.w.dt.day - 1) // 7 + 1; q["mth"] = q.w.dt.year * 12 + q.w.dt.month; q["atr"] = (q.h - q.l).rolling(20).mean(); return q


def monthly(m, sym, p=None):
    q = weeks(m); W = q.groupby("w").agg(h=("h", "max"), l=("l", "min"), o=("o", "first"), q=("q", "first"), i=("i", "max"), n=("i0", "size")); last = W.i.to_dict(); out = []; ti = m.index.to_numpy(); ny = clock(m)[0]
    if p is not None: qp = weeks(p); WP = qp.groupby("w").agg(h=("h", "max"), l=("l", "min")); pt = p.index.to_numpy(); ph, pl = p.high.to_numpy(float), p.low.to_numpy(float)
    G = {k: x for k, x in q.groupby("w")}; d7 = pd.Timedelta("7D"); op = m.open.to_numpy(float); sp = B.COST[sym]
    def put(rule, r, s, ext, T, w):
        f = int(r.i) + 1; nx = w + d7
        if f >= len(op) or nx not in last or (ti[f] - ti[f - 1]) > np.timedelta64(120, "m"): return                     # пятничное закрытие не торгуется
        e = op[f] + (sp if s == 1 else 0.); S = ext - s * .1 * r.atr; sd = max(s * (e - S), 4 * sp); rr = s * (T - e) / sd
        if s * (e - S) > 0 and rr >= 1: out.append((rule, f, last[nx], s, e, sd, rr))
    for w0, a in W.iterrows():
        if a.q not in (1, 3) or a.n < 24: continue
        w = w0 + d7
        if w not in G or w + d7 not in last: continue
        hi = lo = False; H, L = -np.inf, np.inf; tmo = G[w].o.iloc[0]; done = [False, False]
        for u in ((w, w + d7) if a.q == 1 else (w,)):
            for r in G[u].itertuples():
                H, L = max(H, r.h), min(L, r.l); hi |= r.h > a.h; lo |= r.l < a.l
                if hi and lo: break
                if not (hi or lo): continue
                s, ext, T = (-1, H, a.l) if hi else (1, L, a.h)
                if u == w and not done[0] and a.l < r.c < a.h:
                    done[0] = True; put("M1" if a.q == 1 else "M2", r, s, ext, T, u)
                    if a.q == 3 and p is not None and w0 in WP.index:
                        x, y = np.searchsorted(pt, [ti[int(G[w].i0.iloc[0])], ti[int(r.i)]]); y += 1
                        if y > x and not (ph[x:y].max() > WP.h[w0] if hi else pl[x:y].min() < WP.l[w0]): put("M4", r, s, ext, T, u)
                if a.q == 1 and not done[1] and s * (r.c - tmo) > 0 and s * (tmo - ext) > 0: done[1] = True; put("M3", r, s, ext, T, u)
            if hi and lo: break
    return pd.DataFrame(out, columns="rule f end side e sd rr".split())


def run(m, sym, p=None, only=None):
    rng = np.random.default_rng(20261231); res = []; hz = []; ti = m.index.to_numpy(); sp = B.COST[sym]
    def add(rule, tf, k, d, weekly=False):
        if len(d): d = finish(d, m, sym, rng, weekly); d["rule"] = rule; d["tf"] = tf; d["k"] = k; res.append(d)
    metal = sym in ("XAUUSD", "XAGUSD") and p is not None
    for tf in (5, 15, 60):
        f, b = B.features(m, tf, sym, p if metal else None); side = f.side.to_numpy(np.int64); X, e, mss = (f[k].to_numpy(float) for k in ("X", "e", "mss")); leg = np.abs(mss - X); place = (f.z1 | f.z2 | f.pdl | f.asw | f.lsw).to_numpy(); far = np.maximum(.6 * np.abs(e - X), 4 * sp)
        for k in K: add("P", tf, k, limits(m, sym, f[place], tf, far[place], (side * (mss + side * k * leg - e) / far)[place], CAP[tf]))
        tb = b.index.to_numpy()[f.s.to_numpy()] + np.timedelta64(tf, "m"); j = np.searchsorted(ti, tb); ok = place & (j < len(ti)) & (leg > 0); ev = f[ok].assign(j=j[ok], leg=leg[ok]).drop_duplicates(["side", "x", "s"]); hz.append(pd.DataFrame(dict(time=ev.time.to_numpy(), tf=tf, sym=sym, ext=extent(m.high.to_numpy(float), m.low.to_numpy(float), ev.j.to_numpy(np.int64), ev.side.to_numpy(np.int64), ev.mss.to_numpy(float), ev.leg.to_numpy(float), 7200))))
        if not metal: continue
        g = f[f.smt]; add("S1", tf, 0., limits(m, sym, g, tf, g.sdx.to_numpy(), np.full(len(g), 3.), CAP[tf])); g = f[~f.smt]; add("S1-нет", tf, 0., limits(m, sym, g, tf, g.sdx.to_numpy(), np.full(len(g), 3.), CAP[tf]))
        # S2: рисунок и снятие на паре, торгуем этот рынок по рынку после касания на паре; стоп за его собственным экстремумом с момента старого свинга
        g, bp = B.features(p, tf, PAIR[sym], m); g = g[g.smt]; ip = bp.index.to_numpy(); t = ip[g.t.to_numpy()] + np.timedelta64(tf, "m"); a0 = np.searchsorted(ti, ip[g.x.to_numpy()] - np.timedelta64(2 * tf, "m")); z = np.searchsorted(ti, t); s = g.side.to_numpy(np.int64); o, h, l = (m[k].to_numpy(float) for k in ("open", "high", "low")); r = []
        atr = (b.high - b.low).rolling(20).mean(); at = atr.to_numpy()[np.clip(np.searchsorted(b.index.to_numpy() + np.timedelta64(tf, "m"), t, side="right") - 1, 0, None)]
        for i in range(len(g)):
            u, v = a0[i], z[i]
            if v >= len(ti) - 1 or v <= u or ti[v] - t[i] > np.timedelta64(30, "m") or not at[i] > 0: continue
            en = o[v] + (sp if s[i] == 1 else 0.); S = l[u:v].min() - .1 * at[i] if s[i] == 1 else h[u:v].max() + .1 * at[i]
            if s[i] * (en - S) > 0: r.append((v, v + CAP[tf], s[i], en, max(abs(en - S), 4 * sp), 3.))
        add("S2", tf, 0., pd.DataFrame(r, columns="f end side e sd rr".split()))
    q = monthly(m, sym, p)
    for x, d in q.groupby("rule"): add(x, 240, 0., d.drop(columns="rule"), True)
    return pd.concat(res, ignore_index=True), pd.concat(hz, ignore_index=True)


def hazard(q):
    """доля ходов, кончившихся в полосе, среди дошедших до неё; полоса 2–2.5 против среднего соседних; ошибка по месяцам"""
    x, mo = q.ext.to_numpy(), q.mo.to_numpy(); z = np.zeros(len(x)); v = []; psi = np.zeros(len(x))
    for a, w in ((1.5, -.5), (2., 1.), (2.5, -.5)):
        k = x >= a; y = (x < a + .5) & k; p = y.sum() / k.sum(); v.append(p); psi += w * k * (y - p) / k.sum()
    d = v[1] - (v[0] + v[2]) / 2; se = np.sqrt((np.bincount(mo - mo.min(), psi) ** 2).sum()); return v, d, d / se, len(x)


def report(d):
    A = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{d}/last_*.pkl"))], ignore_index=True); Z = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{d}/ext_*.pkl"))], ignore_index=True)
    for q in (A, Z): q["y"] = q.time.dt.year; q["mo"] = q.y * 12 + q.time.dt.month
    N = len(CELLS); print("рынки", sorted(A.sym.unique()), f"проверок {N}, порог p {.05 / N:.4f}")
    def line(q, head, judge=True):
        m, _, n = tstat(q.R, q.mo); dd, t, _ = tstat(q.R - q.C, q.mo); y = q.groupby("y").R.sum(); s = q.groupby("sym").R.mean(); a, b = q.R[q.y < 2023].mean(), q.R[q.y >= 2023].mean()
        ok = m > 0 and p1(t) <= .05 / N and a > 0 and b > 0 and (y > 0).sum() >= 7 and (len(s) == 1 or (s > 0).mean() >= .6); print(f"{head:62s} n={n:6d} RR {q.rr.median():.1f} R {m:+.3f} ({a:+.3f} / {b:+.3f}) над контролем {dd:+.3f} t {t:+.1f} p {p1(t):.4f} | лет {(y > 0).sum()} из {len(y)}, рынков {(s > 0).sum()} из {len(s)}" + (f" | {'ПРИНЯТА' if ok else 'нет'}" if judge else "") + (f" | золото {s['XAUUSD']:+.3f}" if len(s) > 1 and "XAUUSD" in s else ""))
    for r, tf, k in CELLS:
        q = A[(A.rule == r) & (A.tf == tf) & (A.k == k)]; q = q[q.sym == "XAUUSD"] if r[0] == "S" else q; line(q, f"{r} M{tf} {f'−{k:g} ' if k else ''}{NAMES[r]}")
    print("\nдля сравнения, без приговора:")
    for tf in (5, 15, 60):
        for r, sy, nm in (("S1-нет", "XAUUSD", "золото, серебро тоже сняло или пары нет"), ("S1", "XAGUSD", "серебро сняло, золото нет: серебро"), ("S2", "XAGUSD", "золото сняло, серебро нет: серебро")): line(A[(A.rule == r) & (A.tf == tf) & (A.sym == sy)], f"M{tf} {nm}", False)
    print("\nгде кончается ход, доля остановившихся в полосе среди дошедших (порог p 0.0167):")
    for tf in (5, 15, 60):
        v, dd, t, n = hazard(Z[(Z.tf == tf) & Z.ext.notna()]); print(f"M{tf}: n={n} 1.5–2 {v[0]:.3f} | 2–2.5 {v[1]:.3f} | 2.5–3 {v[2]:.3f} | разница {dd:+.4f} t {t:+.2f} p {p1(t):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", required=True); ap.add_argument("--sym"); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
    if a.report: report(a.out)
    else:
        rd = lambda s: pd.read_pickle(f"{a.data}/{s}.pkl"); m = rd(a.sym); p = rd(PAIR[a.sym]) if a.sym in PAIR else None; assert m.index.max() < B.HOLD and (p is None or p.index.max() < B.HOLD), "в файле холдаут"
        r, h = run(m, a.sym, p); r.to_pickle(f"{a.out}/last_{a.sym}.pkl"); h.to_pickle(f"{a.out}/ext_{a.sym}.pkl"); print(a.sym, r.groupby(["rule", "tf"]).size().to_dict())
