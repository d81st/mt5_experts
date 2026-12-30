"""Общее для четырёх идей 2026-12-30 (docs/idea-quarters-value.md): исполнение по минуткам без numba, книга сделок, контроли.

Порядок внутри минуты тот же, что в early_exit.early: открытие за стопом — выход по открытию; плановый выход — по открытию минуты; стоп; тейк; срок.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import three_locks as T  # noqa: E402

Y0, TOUCH = T.Y0, 1e-9
HOLD = P.CUT                                       # 2026-10-16: дальше данные не читаются
YEARS = range(2017, 2027)


def minutes(path):
    m = pd.read_pickle(path); assert m.index.max() < HOLD, "в файле есть холдаут"; return m


def prices(m):
    return dict(px=tuple(m[x].to_numpy().astype(float) for x in ("open", "high", "low", "close")), nt=P.nights_of(m.index), t=m.index.to_numpy().astype("datetime64[ns]"))


def sim(Q, f, d, sd, last, cost, es=None, ew=0, kx=None, tp=None, slip=0., swap=None):
    """Результат в долях sd. es — стоп первые ew минут, kx — минута планового выхода (−1 — нет), tp — тейк в ценах. Возврат: R, минута выхода, причина
    (0 срок, 1 стоп, 2 ранний стоп, 3 плановый, 4 тейк)."""
    o, h, l, c = Q["px"]; nt = Q["nt"]; swap = P.SWAP if swap is None else swap; N = len(f); R = np.full(N, np.nan); X = np.full(N, -1); W = np.full(N, -1)
    ok = np.flatnonzero((last >= 0) & (sd > 0)); kx = np.full(N, -1) if kx is None else kx
    for part in np.array_split(ok, max(1, len(ok) // 1500)):
        if not len(part):
            continue
        L = last[part]; K = np.arange(L.max() + 1); J = f[part][:, None] + K; J = np.minimum(J, len(o) - 1); live = K <= L[:, None]; s = d[part][:, None]; e = o[f[part]] + np.where(d[part] == 1, cost, 0.); add = np.where(d[part] == 1, 0., cost)[:, None]
        op = s * (o[J] - e[:, None]) - add; dn = np.where(s == 1, l[J] - e[:, None], e[:, None] - h[J] - add); g = np.repeat(sd[part][:, None], len(K), 1)
        if es is not None:
            g[:, :ew] = np.minimum(es[part], sd[part])[:, None]
        big = len(K) + 9; first = lambda m: np.where((m & live).any(1), (m & live).argmax(1), big)
        a = first(dn <= -g + TOUCH); x = np.where((kx[part] >= 0) & (kx[part] <= L), kx[part], big); b = np.full(len(part), big)
        if tp is not None:
            up = np.where(s == 1, h[J] - e[:, None], e[:, None] - l[J] - add); b = first(up >= tp[part][:, None])
        k = np.minimum.reduce([a, x, b, L]); r = np.arange(len(part)); opk, gk = op[r, k], g[r, k]
        end = s[:, 0] * (c[f[part] + k] - e) - add[:, 0]; why = np.where(x == k, 3, np.where(a == k, np.where(k < ew, 2, 1), np.where(b == k, 4, 0)))
        v = np.select([why == 3, (why == 1) | (why == 2), why == 4], [opk - slip, np.where(k > 0, np.minimum(opk, -gk), -gk) - slip, np.where(k > 0, np.maximum(opk, tp[part]), tp[part]) if tp is not None else 0.], end)
        j = f[part] + k; R[part] = (v - np.where(d[part] == 1, (nt[j] - nt[f[part]]) * swap, 0.)) / sd[part]; X[part] = j; W[part] = why
    return R, X, W


def book(te, d, f, last, R, X, m=None):
    """Одна позиция: сигнал при открытой сделке пропускается."""
    i = np.flatnonzero((last >= 0) & np.isfinite(R) & (True if m is None else m)); i = i[P.one_position(f[i], X[i])] if len(i) else i; t = pd.DatetimeIndex(te[i])
    return pd.DataFrame(dict(i=i, te=t, d=d[i], R=R[i], y=t.year, mo=(t.year - 2017) * 12 + t.month - 1))


def stat(b):
    r = b.R.to_numpy(); eq = np.r_[0, r.cumsum()]; dd = (np.maximum.accumulate(eq) - eq).max(); y = b.groupby("y").R.sum().reindex(YEARS, fill_value=0.); mo = np.bincount(b.mo, r, 118)
    return dict(n=len(b), R=r.mean() if len(b) else np.nan, total=eq[-1], dd=dd, rdd=eq[-1] / dd if dd else np.inf, sharpe=mo.mean() / mo.std() * np.sqrt(12), e1=b.R[b.y < 2023].mean(), e2=b.R[b.y >= 2023].mean(), years=int((y > 0).sum()), by=" ".join(f"{v:+.0f}" for v in y))


def line(name, s, extra=""):
    print(f"{name:34s} сделок {s['n']:5d}, {s['R']:+.3f} (2017–22 {s['e1']:+.3f}, 2023–26 {s['e2']:+.3f}), итог {s['total']:+7.1f}, просадка {s['dd']:5.1f}, отн. {s['rdd']:+.2f}, Шарп {s['sharpe']:+.2f}, лет {s['years']} | {s['by']}{extra}")


def pool(D):
    """Все 15-минутные моменты с 2017-04-03 и их ячейки год × час × D1 — для случайных входов."""
    gt = np.unique(D.m1.index[D.m1.index >= Y0].floor("15min").to_numpy()).astype("datetime64[ns]"); f, last, _, atr, c = D.window(gt); ok = np.flatnonzero(last >= 0)
    return dict(f=f, last=last, atr=atr, g=pd.Series(ok).groupby(c[ok]).apply(np.asarray))


def draw(G, cell, n, rng):
    g = G["g"]; return np.array([g[c][rng.integers(0, len(g[c]), n)] if c in g.index else np.full(n, -1) for c in cell])


def noisy(Q, rng):
    o, h, l, c = (x + rng.normal(0, .03, len(x)) for x in Q["px"]); return dict(Q, px=(o, np.maximum.reduce([o, h, l, c]), np.minimum.reduce([o, h, l, c]), c))


def on_other(D, te, last, Q):
    """Те же сигналы, исполнение по минуткам другого брокера (с 2023 года)."""
    t = Q["t"]; f = np.minimum(np.searchsorted(t, te), len(t) - 1); ok = (last >= 0) & (te >= np.datetime64("2023-01-01")) & (t[f] - te < np.timedelta64(5, "m"))
    la = np.searchsorted(t, D.t[np.minimum(np.searchsorted(D.t, te) + np.maximum(last, 0), len(D.t) - 1)], side="right") - 1 - f; return f, np.where(ok & (la > 0), la, -1)


def pval(null, obs):
    return (np.sum(np.asarray(null) >= obs) + 1) / (len(null) + 1)


def check_sim(D, te, d, f, last, atr):
    """Сверка с прежним движком early_exit.early (стоп 3 ATR, ранний стоп 1 ATR / 6 ч, проскальзывание) и с three_locks (тейк)."""
    import early_exit as E
    Q = prices(D.m1); sd = np.maximum(3 * atr, P.MIN_STOP); i = np.flatnonzero(last >= 0)[::7]; a = (f[i], d[i], sd[i])
    for es, ew, sl in ((np.full(len(i), 1e9), 0, 0.), (E.esd(1., atr[i]), 360, 0.), (E.esd(1., atr[i]), 360, .1)):
        r, x, k = E.early(*D.px, D.nt, *a, es, ew, last[i], .17, sl); R, X, W = sim(Q, *a, last[i], .17, es=es, ew=ew, slip=sl); assert np.allclose(r, R) and (x == X).all() and ((k >= 0) == (W == 2)).all()
    r, x = D.run(f[i], d[i], sd[i], np.full(len(i), 1.), last[i], .17); R, X, _ = sim(Q, *a, last[i], .17, tp=sd[i]); assert np.allclose(r, R) and (x == X).all()
    print("движок совпал с прежним:", 4 * len(i), "сделок")
