"""Детектор «грамматика автора»: снятие свинга → слом → возврат к точке в импульсе. Привязки взяты из сверки ~500 графиков с настоящими свечами
(docs/idea-bricks.md): ликвидность — свинг, слом — закрытие за последним мелким свингом до экстремума, OB Open — открытие последней встречной
свечи, FVG — разрыв трёх свечей того же ТФ. Продажа — зеркально через знак цены. Всё на закрытых свечах."""
import numpy as np
from numba import njit

KIND = {0: "fvg", 1: "ob", 2: "mss", 3: "fvg2"}


@njit(cache=True)
def pivots(x, L):
    """True там, где x — минимум среди L свечей слева и справа."""
    n = len(x); p = np.zeros(n, np.bool_)
    for i in range(L, n - L):
        ok = True
        for j in range(i - L, i + L + 1):
            if x[j] < x[i] or (x[j] == x[i] and j < i):
                ok = False; break
        p[i] = ok
    return p


@njit(cache=True)
def scan(o, h, l, c, L, look, mss_wait, ord_wait):
    """Возврат строк: x, бар слома, бар касания, вид входа, цена входа, экстремум, верх импульса до касания, снятый уровень, его бар, сколько свингов снято,
    уровень слома, его бар, низ и верх FVG. Бар касания — первый бар после слома, где low <= входа (заявка стоит с закрытия слома или свечи после)."""
    n = len(o); pl = pivots(l, L); ph = pivots(-h, 1); out = []
    act = np.empty(4000, np.int64); na = 0; x = -1; nsw = 0; lev = 0.0; levb = -1
    for i in range(2 * L, n):
        # прошлый бар подтвердил свинг i-L-1 (известен к открытию i)
        k = i - L - 1
        if k >= 0 and pl[k]:
            act[na] = k; na += 1
        m = 0; hit = 0
        for a in range(na):
            b = act[a]
            if i - b > look:
                continue
            if l[i] < l[b]:
                hit += 1; lev2 = l[b]
                if x < 0 or i - x > mss_wait:
                    x = i; nsw = 0; lev = l[b]; levb = b
                if l[b] < lev or nsw == 0:
                    lev = l[b]; levb = b
                nsw += 1
                continue
            act[m] = b; m += 1
        na = m
        if x < 0:
            continue
        if l[i] < l[x]:
            x = i
        if i - x > mss_wait:
            x = -1; continue
        # уровень слома: последний свинг-хай до экстремума
        ml = -1
        for j in range(x - 1, max(x - 40, 1), -1):
            if ph[j]:
                ml = j; break
        if ml < 0:
            ml = max(x - 3, 0)
        if i > x and c[i] > h[ml]:
            s = i
            # кандидаты: FVG импульса (последний и первый), OB, сам уровень слома
            f1 = -1; f2 = -1; f0 = -1       # f0 — последний разрыв, известный уже на закрытии слома (для заявок, стоящих с s)
            for q in range(x + 1, min(s + 1, n - 1) + 1):
                if q >= 2 and l[q] > h[q - 2]:
                    if f2 < 0:
                        f2 = q
                    f1 = q
                    if q <= s: f0 = q
            ob = -1
            for q in range(s, max(x - 3, 0) - 1, -1):
                if c[q] < o[q] and o[q] < c[s]:
                    ob = q; break
            for kind in range(4):
                st = s
                if kind == 0:
                    if f1 < 0: continue
                    e = l[f1]; st = max(s, f1)
                elif kind == 1:
                    if ob < 0: continue
                    e = o[ob]
                elif kind == 2:
                    e = h[ml]
                else:
                    if f2 < 0 or f2 == f1: continue
                    e = l[f2]; st = max(s, f2)
                if e <= l[x]: continue
                hi = h[x]
                for q in range(x, st + 1): hi = max(hi, h[q])
                for t in range(st + 1, min(st + ord_wait, n - 1) + 1):
                    if l[t] <= e:
                        q = f1 if kind == 0 else (f2 if kind == 3 else f0)
                        out.append((x, s, t, kind, e, l[x], hi, lev, levb, nsw, h[ml], ml, h[q - 2] if q >= 2 else np.nan, l[q] if q >= 2 else np.nan, st,
                                    l[f0] if f0 >= 0 else np.nan, o[ob] if ob >= 0 else np.nan, h[f0 - 2] if f0 >= 0 else np.nan))
                        break
                    hi = max(hi, h[t])
            x = -1
    return out


COLS = "x s t kind e X hi lev levb nsw mss mlb fbot ftop st kf ko kb".split()      # kf, ko, kb — верх разрыва, OB Open, низ разрыва, известные на закрытии слома


def setups(tf, L=5, look=120, mss_wait=40, ord_wait=60):
    """tf — DataFrame с open/high/low/close. Цены в результате настоящие, side ±1."""
    import pandas as pd
    A = {k: tf[k].to_numpy(float) for k in ("open", "high", "low", "close")}; R = []
    for side in (1, -1):
        o, h, l, c = (A["open"], A["high"], A["low"], A["close"]) if side == 1 else (-A["open"], -A["low"], -A["high"], -A["close"])
        r = pd.DataFrame(scan(o, h, l, c, L, look, mss_wait, ord_wait), columns=COLS); r["side"] = side
        for k in ("e", "X", "hi", "lev", "mss", "fbot", "ftop", "kf", "ko", "kb"): r[k] *= side
        R.append(r)
    return pd.concat(R, ignore_index=True)
