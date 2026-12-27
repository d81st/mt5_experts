"""Библиотека паттернов из скриншотов: перевес над случайным входом — docs/prereg/2026-12-22-pattern-lab.md.

    python3 tester/tools/pattern_lab.py --h1 bars_XAUUSDm_H1.csv [--selftest]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import screen as S  # noqa: E402
from structure import htf_on  # noqa: E402

HZ = (1, 4, 12, 24)
NAMES = ("sweep", "pdl_sweep", "mss", "breaker", "mitigation", "fvg", "fvg_return", "ob_return", "ifvg", "crt",
         "rejection")
NPERM, SEED = 5000, 20261222


def trading_day(t):
    """Торговый день UTC; воскресные 1–2 часа относятся к понедельнику (исправлено 2026-12-27)."""
    t = pd.DatetimeIndex(t)
    return (t.normalize() + pd.to_timedelta((t.dayofweek == 6).astype(int), unit="D")).to_numpy()


def swings(h, l):
    """Свинги 2/2: списки индексов максимумов и минимумов; известны через 2 бара."""
    n = len(h)
    k = np.arange(2, n - 2)
    hi = k[(h[k] > h[k - 1]) & (h[k] > h[k - 2]) & (h[k] >= h[k + 1]) & (h[k] >= h[k + 2])]
    lo = k[(l[k] < l[k - 1]) & (l[k] < l[k - 2]) & (l[k] <= l[k + 1]) & (l[k] <= l[k + 2])]
    return hi, lo


def retest(l, c, j, lvl, floor, W, n):
    """Первое касание уровня lvl сверху после бара j за W баров; сигнал, если закрытие не ниже floor."""
    for m in range(j + 1, min(j + 1 + W, n)):
        if l[m] <= lvl:
            return m if c[m] >= floor else None
    return None


def detect(o, h, l, c, atr, day):
    """Бычьи сигналы: имя -> отсортированные уникальные индексы закрытых баров."""
    n = len(c)
    out = {k: set() for k in NAMES}
    hi, lo = swings(h, l)
    low20 = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    # свип 20-барного минимума -> слом последнего свинг-хая -> возврат к пробитому уровню (breaker)
    for i in np.flatnonzero((l < low20) & (c > low20)):
        out["sweep"].add(i)
        p = np.searchsorted(hi, i - 2, side="right") - 1          # подтверждён к бару i
        if p < 0:
            continue
        ref = h[hi[p]]
        if ref <= c[i]:
            continue
        for j in range(i + 1, min(i + 13, n)):
            if c[j] < l[i]:
                break
            if c[j] > ref:
                out["mss"].add(j)
                m = retest(l, c, j, ref, ref, 24, n)
                if m is not None:
                    out["breaker"].add(m)
                break
    # минимум L, свинг-хай H, более высокий минимум HL (без свипа) -> слом H -> возврат к H (mitigation)
    for a, b in zip(lo[:-1], lo[1:]):
        if not (l[b] > l[a]) or a < 20 or l[a] > l[a - 20:a].min():
            continue
        x = hi[(hi > a) & (hi < b)] if b - a < 200 else []
        if not len(x):
            continue
        H = h[x].max()
        for j in range(b + 2, min(b + 27, n)):
            if c[j] < l[b]:
                break
            if c[j] > H:
                m = retest(l, c, j, H, H, 24, n)
                if m is not None:
                    out["mitigation"].add(m)
                break
    # FVG, возврат в него, возврат в order block, IFVG
    for i in range(16, n):
        g = 0.2 * atr[i]
        if l[i] - h[i - 2] >= g:
            out["fvg"].add(i)
            m = retest(l, c, i, l[i], h[i - 2], 50, n)
            if m is not None:
                out["fvg_return"].add(m)
            ks = [k for k in range(i - 1, i - 6, -1) if c[k] < o[k]]
            if ks and l[ks[0]] < l[ks[0] - 1]:                    # OB снял минимум прошлой свечи
                m = retest(l, c, i, o[ks[0]], l[ks[0]], 50, n)
                if m is not None:
                    out["ob_return"].add(m)
        if l[i - 2] - h[i] >= g:
            up = np.flatnonzero(c[i + 1:i + 51] > l[i - 2])
            if len(up):
                out["ifvg"].add(i + 1 + up[0])
    r = h - l
    k = np.arange(1, n)
    out["crt"] = set(k[(l[k] < l[k - 1]) & (h[k] <= h[k - 1]) & (c[k] > l[k - 1]) & (c[k] < h[k - 1])
                       & (r[k - 1] >= atr[k])])
    out["rejection"] = set(np.flatnonzero((np.minimum(o, c) - l >= 0.6 * r) & (r >= atr)))
    # первое снятие минимума прошлого дня с закрытием обратно
    st = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    en = np.r_[st[1:], n]
    for q in range(1, len(st)):
        pdl = l[st[q - 1]:en[q - 1]].min()
        x = np.flatnonzero(l[st[q]:en[q]] < pdl)
        if len(x) and c[st[q] + x[0]] > pdl:
            out["pdl_sweep"].add(st[q] + x[0])
    return {k: np.array(sorted(v), int) for k, v in out.items()}


def signals(o, h, l, c, atr, day):
    b = detect(o, h, l, c, atr, day)
    s = detect(-o, -l, -h, -c, atr, day)
    return {k: (np.r_[b[k], s[k]], np.r_[np.ones(len(b[k]), int), -np.ones(len(s[k]), int)]) for k in NAMES}


def selftest():
    rng = np.random.default_rng(0)
    c = 2000 + np.cumsum(rng.normal(0, 3, 3000)); o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.exponential(2, 3000); l = np.minimum(o, c) - rng.exponential(2, 3000)
    atr = pd.Series(h - l).rolling(14).mean().to_numpy(); day = np.arange(3000) // 23
    full = signals(o, h, l, c, atr, day)
    for cut in (1500, 2200, 2777):                                 # без заглядывания: обрезка не меняет прошлое
        part = signals(o[:cut], h[:cut], l[:cut], c[:cut], atr[:cut], day[:cut])
        for k in NAMES:
            i, d = full[k]; a = set(zip(i[i < cut], d[i < cut])); b = set(zip(*part[k]))
            assert a == b, (k, cut, len(a ^ b))
    print("selftest OK:", {k: len(full[k][0]) for k in NAMES})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="tester/results/pattern-data")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    d = S.load_m5(a.h1)[["open", "high", "low", "close"]]
    d = d[(d.index >= "2016-06-01") & (d.index < "2026-10-16")]
    F = S.Frame(d, "H1"); n = F.n
    atr = F.atr(14); d1 = htf_on(F, S.resample(d, "1D"), "1D", 5)
    t = F.t; year = t.year.to_numpy(); month = (year * 12 + t.month).to_numpy()
    sig = signals(F.o, F.h, F.l, F.c, atr, trading_day(t))
    fwd = np.full((n, len(HZ)), np.nan)
    for q, hz in enumerate(HZ):
        fwd[:n - hz, q] = (F.c[hz:] - F.o[1:n - hz + 1]) / atr[:n - hz]
    cell = pd.Series(list(zip(year, F.hour, d1)))
    base = np.column_stack([pd.Series(fwd[:, q]).groupby(cell).transform("mean") for q in range(len(HZ))])
    ok = year >= 2017
    um = np.unique(month[ok]); mi = np.searchsorted(um, month)
    rows, M = [], []
    for k in NAMES:
        i, dr = sig[k]
        for mode in ("все", "по D1"):
            m = ok[i] & ((d1[i] == dr) | (mode == "все"))
            for q, hz in enumerate(HZ):
                e = dr[m] * (fwd[i[m], q] - base[i[m], q]); g = np.isfinite(e); e, ii = e[g], i[m][g]
                M.append(np.bincount(mi[ii], e, len(um)))
                old = year[ii] < 2023
                rows.append(dict(pattern=k, mode=mode, h=hz, n=len(e), edge=e.mean(), e_17_22=e[old].mean(),
                                 e_23_26=e[~old].mean()))
    M = np.array(M); sd = np.sqrt((M ** 2).sum(1)); T = M.sum(1) / sd
    rng = np.random.default_rng(SEED)
    mx = np.abs((rng.choice([-1, 1], (NPERM, len(um))) @ M.T) / sd).max(1)
    df = pd.DataFrame(rows); df["t"] = T
    df["p_adj"] = [(np.sum(mx >= abs(x)) + 1) / (NPERM + 1) for x in T]
    cost = 0.25 / np.nanmedian(atr[ok])
    df["edge_ok"] = (df.p_adj <= .05) & (np.sign(df.e_17_22) == np.sign(df.e_23_26)) & (df.edge.abs() > cost)
    os.makedirs(a.out, exist_ok=True); df.to_csv(f"{a.out}/pattern-lab-h1.csv", index=False)
    top = np.minimum(F.o, F.c); bot = np.maximum(F.o, F.c)
    gap = np.r_[False, np.diff(t.to_numpy()) == np.timedelta64(1, "h")]
    vi = gap[1:] & ((top[1:] - bot[:-1] > .05 * atr[1:]) | (top[:-1] - bot[1:] > .05 * atr[1:]))
    print(f"баров {ok.sum()}, издержки {cost:.3f} ATR, |t| 95 % случайного максимума {np.quantile(mx, .95):.2f}, "
          f"volume imbalance: {vi.sum()}")
    # контроль линейки (вне 88 тестов): сигнал Alchemist, покупки по D1
    up, dn = S.h4_filter(d, F)
    ia = np.array([x - 1 for x, s_ in S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20)) if s_ == 1])
    ia = ia[ok[ia] & (d1[ia] == 1)]
    for lab, cells in (("та же сторона D1", [year, F.hour, d1]), ("без знания D1", [year, F.hour])):
        for q, hz in enumerate(HZ[1:], 1):
            b = pd.Series(fwd[:, q]).groupby([pd.Series(x) for x in cells]).transform("mean").to_numpy()
            e = fwd[ia, q] - b[ia]; g = np.isfinite(e); ms = np.bincount(mi[ia][g], e[g]); o_ = year[ia][g] < 2023
            print(f"контроль Alchemist, {lab}, {hz} ч: {e[g].mean():+.3f} (2017-22 {e[g][o_].mean():+.3f}, "
                  f"2023-26 {e[g][~o_].mean():+.3f}), t {ms.sum() / np.sqrt((ms ** 2).sum()):.2f}")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
