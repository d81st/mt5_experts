"""Паттерны в торговле: возврат к пробитому уровню, свип как запрет, объединение всех паттернов —
docs/prereg/2026-12-22-pattern-combo.md. Все сделки: вход на открытии минуты, стоп 3 ATR14 H1, выход через 24 часа.

    python3 tester/tools/pattern_combo.py --ex-h1 .. --ex-m1 .. --b2-h1 .. --b2-m1-hist .. [--count]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import broker_compare as BC  # noqa: E402
import param_sweep as P  # noqa: E402
import pattern_lab as L  # noqa: E402
import screen as S  # noqa: E402
from structure import htf_on  # noqa: E402

N, MULT, WIN = 24, 3.0, 12
FAM = {"wick": ("sweep", "pdl_sweep", "crt", "rejection"), "struct": ("mss", "breaker", "mitigation"),
       "gap": ("fvg", "fvg_return"), "ob": ("ob_return",), "ifvg": ("ifvg",)}
NRUN, SEED = 2000, 20261222
YEARS = np.arange(2017, 2027)
G = {}


def _part(a):
    s, e = a
    f, d, sd, last = (x[s:e] for x in (G["f"], G["d"], G["sd"], G["last"]))
    w = P.Windows(*G["m1"], f, d, int(last.max()) + 1)
    r, k = w.run(sd, last, None, None)
    return r, k


def outcomes(m1, F, te, d, pool_n=4):
    """R и минута выхода для входов в моменты te. nan — входа нет (разрыв, нет ATR, конец данных)."""
    t = m1.index.to_numpy()
    kb = np.searchsorted(F.t.to_numpy(), te, side="right") - 1                # бар H1, внутри которого вход
    atr = F.atr(14)
    ok = (kb >= 15) & (kb + N < F.n)
    kk = np.minimum(kb + N, F.n - 1)
    f = np.searchsorted(t, te)
    ok &= f < len(t) - 1
    f = np.minimum(f, len(t) - 2)
    ok &= (t[f] - te) < np.timedelta64(5, "m")
    sd = np.maximum(MULT * atr[np.maximum(kb - 1, 0)], P.MIN_STOP)
    ok &= np.isfinite(sd)
    end = F.t.to_numpy()[kk] + (te - F.t.to_numpy()[kb])
    last = np.searchsorted(t, end) - 1 - f
    ok &= (last > 0) & (last < 3000)
    R, X = np.full(len(te), np.nan), np.full(len(te), -1)
    q = np.flatnonzero(ok)
    G.update(f=f[q], d=np.broadcast_to(d, len(te))[q].copy(), sd=sd[q], last=last[q],
             m1=(t, *(m1[x].to_numpy() for x in ("open", "high", "low", "close")), P.nights_of(m1.index)))
    ch = [(a, min(a + 300, len(q))) for a in range(0, len(q), 300)]
    with Pool(pool_n) as p:
        res = p.map(_part, ch, chunksize=4)
    R[q] = np.concatenate([x[0] for x in res]); X[q] = f[q] + np.concatenate([x[1] for x in res])
    return R, X, f


class Grid:
    """Сетка входов (каждый H1 или M15): исход покупки и продажи с любого бара, ячейка год × час × D1."""

    def __init__(self, m1, F, bars, d1):
        self.te = bars.index.to_numpy()
        T = bars.index
        kb = np.maximum(np.searchsorted(F.t.to_numpy(), self.te, side="right") - 2, 0)     # последний закрытый H1
        self.d1 = d1[kb]
        self.y, self.mo = T.year.to_numpy(), (T.year * 12 + T.month).to_numpy()
        self.cell = pd.factorize(pd.Series(list(zip(self.y, T.hour, self.d1))))[0]
        self.R, self.X = {}, {}
        for d in (1, -1):
            self.R[d], self.X[d], self.f = outcomes(m1, F, self.te, d)

    def book(self, idx, dr):
        """Одна позиция за раз; idx — бар входа (открытие), dr — сторона."""
        idx, dr = np.asarray(idx, int), np.asarray(dr, int)
        r = np.where(dr == 1, self.R[1][idx], self.R[-1][idx])
        x = np.where(dr == 1, self.X[1][idx], self.X[-1][idx])
        m = np.isfinite(r) & (self.y[idx] >= 2017)
        idx, dr, r, x = idx[m], dr[m], r[m], x[m]
        s = P.one_position(self.f[idx], x) if len(idx) else np.array([], int)
        return pd.DataFrame(dict(i=idx[s], d=dr[s], R=r[s], y=self.y[idx[s]], mo=self.mo[idx[s]]))

    def random(self, b, rng):
        """Средний R случайных входов: та же ячейка год × час × D1, та же сторона."""
        tot = np.zeros(NRUN)
        for (c, d), g in b.groupby([self.cell[b.i], b.d.to_numpy()]):
            pool = self.R[d][(self.cell == c) & np.isfinite(self.R[d])]
            tot += pool[rng.integers(0, len(pool), (NRUN, len(g)))].sum(1)
        return tot / len(b)


def stat(b, w=1.0):
    r = b.R.to_numpy() * w
    eq = np.r_[0, np.cumsum(r)]
    dd = (np.maximum.accumulate(eq) - eq).max()
    yr = b.groupby("y").R.sum().reindex(YEARS, fill_value=0) * w
    return dict(n=len(b), R=b.R.mean(), total=eq[-1], dd=dd, rdd=eq[-1] / dd if dd else np.inf,
                e1722=b.R[b.y < 2023].mean(), e2326=b.R[b.y >= 2023].mean(), yplus=int((yr > 0).sum()),
                yr=" ".join(f"{v:+.0f}" for v in yr))


def recent(sig, n, W=WIN):
    """Последний сигнал паттерна за W закрытых баров: +1 / −1 / 0 на закрытии каждого бара."""
    v = np.zeros(n)
    i, d = sig
    for a, s in sorted(zip(i, d)):
        v[a:a + W] = s
    return v


def load(a):
    """Бары в UTC; с --cache — из файла, если он уже собран."""
    if a.cache and os.path.exists(a.cache):
        return pd.read_pickle(a.cache)
    r = build(a)
    if a.cache:
        pd.to_pickle(r, a.cache)
    return r


def build(a):
    exh = BC.load(a.ex_h1); exh = exh[exh.index < P.CUT]
    exm = BC.load(a.ex_m1); exm = exm[(exm.index < P.CUT) & (exm.index >= "2023-01-01")]
    b2h = BC.load(a.b2_h1)
    w = BC.weekly_offsets(exh[exh.index >= b2h.index[0] - pd.Timedelta("7D")], b2h)
    delta = pd.Series((w["k"] - w["rule"]).to_numpy(), index=w["week"])
    hist = BC.load(a.b2_m1_hist)
    off = BC.rule_offset(hist.index) + delta.reindex(pd.DatetimeIndex(hist.index).to_period("W")).fillna(0).to_numpy()
    hist = BC.to_utc(hist, off)
    cols = ["open", "high", "low", "close"]
    m1 = pd.concat([hist[hist.index < "2023-01-01"][cols], exm[cols]])
    h1 = exh[exh.index >= "2016-06-01"][cols]
    return h1, m1


def line(name, s, p=None):
    print(f"{name:34s} n={s['n']:5d} R={s['R']:+.3f} ({s['e1722']:+.3f} / {s['e2326']:+.3f}) итог {s['total']:+7.1f} "
          f"просадка {s['dd']:6.1f} отн. {s['rdd']:+5.2f} лет+ {s['yplus']:2d}/10"
          + (f" | p={p:.3f}" if p is not None else "") + f" | {s['yr']}")


def pvals(books, grids, rng):
    """p против случайных и с поправкой на число вариантов (максимум z)."""
    Z, obs = [], []
    for b, g in zip(books, grids):
        s = g.random(b, rng); m, sd = s.mean(), s.std()
        Z.append((s - m) / sd); obs.append((b.R.mean() - m) / sd)
        print(f"      случайные: R {m:+.3f} ± {sd:.3f}, z={obs[-1]:+.2f}, p={(np.sum(Z[-1] >= obs[-1]) + 1) / (NRUN + 1):.3f}")
    mx = np.max(Z, axis=0)
    return [(np.sum(mx >= o) + 1) / (NRUN + 1) for o in obs]


def ridge_book(Xf, y, F, g, rows_ok, cols):
    """Переобучение раз в год на прошлом (с 2017), проверка 2019–2026; вход при |прогнозе| выше 90 % обучающих."""
    yr = F.t.year.to_numpy(); pred = np.zeros(F.n); W = []
    for Y in range(2019, 2027):
        tr = np.flatnonzero((yr < Y) & rows_ok)
        tr = tr[tr < np.flatnonzero(yr == Y)[0] - 48]
        A = Xf[tr][:, cols]; sd = A.std(0); sd[sd == 0] = 1; A = A / sd
        w = np.linalg.solve(A.T @ A + len(tr) * np.eye(len(cols)), A.T @ y[tr]); W.append(w)
        thr = np.quantile(np.abs(A @ w), .9)
        te = np.flatnonzero(yr == Y); q = Xf[te][:, cols] / sd @ w
        pred[te] = np.where(np.abs(q) > thr, np.sign(q), 0)
    k = np.flatnonzero(pred[:-1] != 0)
    return g.book(k + 1, pred[k]), np.array(W)


def main():
    ap = argparse.ArgumentParser()
    for x in ("--ex-h1", "--ex-m1", "--b2-h1", "--b2-m1-hist"):
        ap.add_argument(x, required=True)
    ap.add_argument("--cache"); ap.add_argument("--count", action="store_true"); a = ap.parse_args()
    h1, m1 = load(a)
    F = S.Frame(h1, "H1"); n = F.n; atr = F.atr(14)
    d1 = htf_on(F, S.resample(h1, "1D"), "1D", 5)
    sig = L.signals(F.o, F.h, F.l, F.c, atr, F.t.normalize().to_numpy())
    up, dn = S.h4_filter(h1, F)
    raw = S.alch_signals(F, up, dn, 200, 21, 100, cc=S.cci(F, 20))
    al = np.array([i for i, d in raw if d == 1 and d1[i - 1] == 1])                          # бар входа
    vote = {k: recent(sig[k], n) for k in L.NAMES}
    fam = np.column_stack([np.sign(sum(vote[k] for k in v)) for v in FAM.values()]).sum(1)
    si, sd_ = sig["sweep"]
    down = recent((si[sd_ == 1], sd_[sd_ == 1]), n) > 0                                       # свип вниз за 12 баров
    m15 = S.resample(m1, "15min").dropna(); a15 = S.Frame(m15, "M15").atr(14)
    s15 = L.signals(*(m15[x].to_numpy() for x in ("open", "high", "low", "close")), a15, m15.index.normalize().to_numpy())

    def rt(s):
        i = np.r_[s["breaker"][0], s["mitigation"][0]]; d = np.r_[s["breaker"][1], s["mitigation"][1]]
        return i, d
    if a.count:
        y = F.t.year.to_numpy()
        i, d = rt(sig); print("возврат H1:", (y[i] >= 2017).sum()); i, _ = rt(s15)
        print("возврат M15:", (m15.index.year.to_numpy()[i] >= 2017).sum())
        k = al[y[al] >= 2017]; print("Alchemist сигналов", len(k), "под запретом", down[k - 1].sum())
        print("согласие семейств ≥3 по D1, часов:", ((np.abs(fam) >= 3) & (np.sign(fam) == d1) & (y >= 2017)).sum(),
              "| Alchemist при сумме голосов ≥1:", (fam[k - 1] >= 1).sum())
        return
    rng = np.random.default_rng(SEED)
    g1 = Grid(m1, F, h1, d1); g15 = Grid(m1, F, m15, d1)
    base = g1.book(al, np.ones(len(al), int)); sb = stat(base)
    print("## База"); line("Alchemist long x24", sb)

    print("\n## 1. Возврат к пробитому уровню")
    bs, gs, nm = [], [], []
    for lab, s, g in (("H1", sig, g1), ("M15", s15, g15)):
        i, d = rt(s); m = i + 1 < len(g.te); i, d = i[m] + 1, d[m]
        for mode in ("все", "по D1"):
            q = (g.d1[i] == d) | (mode == "все")
            bs.append(g.book(i[q], d[q])); gs.append(g); nm.append(f"возврат {lab}, {mode}")
    for x, b, p in zip(nm, bs, pvals(bs, gs, rng)):
        line(x, stat(b), p)

    print("\n## 2. Свип вниз как запрет для Alchemist")
    veto = down[al - 1]
    vb = g1.book(al[~veto], np.ones((~veto).sum(), int)); sv = stat(vb); line("Alchemist с запретом", sv)
    line("только запрещённые сигналы", stat(g1.book(al[veto], np.ones(veto.sum(), int))))
    cnt = []
    for _ in range(NRUN):
        keep = np.ones(len(al), bool); keep[rng.choice(len(al), veto.sum(), replace=False)] = False
        cnt.append(g1.book(al[keep], np.ones(keep.sum(), int)).R.mean())
    print(f"      p против случайного выбрасывания: {(np.sum(np.array(cnt) >= sv['R']) + 1) / (NRUN + 1):.3f}")

    print("\n## 3. Объединение")
    parts = []
    for k in L.NAMES:
        i, d = sig[k]; m = i + 1 < n; parts.append(g1.book(i[m] + 1, d[m]))
    e0 = pd.concat(parts).sort_values("i", kind="stable")
    k = np.flatnonzero((np.abs(fam[:-1]) >= 3) & (np.sign(fam[:-1]) == d1[:-1]))
    e1 = g1.book(k + 1, np.sign(fam[k]))
    rng_pos = (pd.Series(F.c) - pd.Series(F.l).rolling(120).min()) / (pd.Series(F.h).rolling(120).max()
                                                                     - pd.Series(F.l).rolling(120).min()) - .5
    h4 = np.nan_to_num(np.asarray(up, float)) - np.nan_to_num(np.asarray(dn, float))
    ax = np.array([(i - 1, d) for i, d in raw if d1[i - 1] == d])
    ctx = [d1, h4, rng_pos.to_numpy(), (atr / pd.Series(atr).rolling(20).mean() - 1).to_numpy() * d1,
           recent((ax[:, 0], ax[:, 1]), n, 24)]
    Xf = np.column_stack([vote[k_] for k_ in L.NAMES] + ctx)
    y24 = np.full(n, np.nan); y24[:n - N] = (F.c[N:] - F.o[1:n - N + 1]) / atr[:n - N]
    okr = np.isfinite(Xf).all(1) & np.isfinite(y24) & (F.t.year.to_numpy() >= 2017)
    Xf = np.nan_to_num(Xf); y24 = np.nan_to_num(y24); q = len(L.NAMES)
    e2, W = ridge_book(Xf, y24, F, g1, okr, list(range(q + 5)))
    ps = pvals([e0, e1, e2], [g1] * 3, rng)
    line("О1 портфель: все 11 по 1/11", stat(e0, 1 / 11), ps[0])
    line("О2 голосование ≥3 из 5 по D1", stat(e1), ps[1])
    line("О3 обучаемая сумма (2019+)", stat(e2), ps[2])
    e2c, _ = ridge_book(Xf, y24, F, g1, okr, list(range(q, q + 5)))
    line("   справка: О3 без паттернов", stat(e2c)); line("   справка: Alchemist 2019+", stat(base[base.y >= 2019]))
    print("   средние веса О3:", ", ".join(f"{a_} {v:+.3f}" for a_, v in
                                           zip(list(L.NAMES) + ["D1", "H4", "место", "ATR", "Alchemist"], W.mean(0))))
    ag = fam[al - 1] >= 1
    e4 = g1.book(al[ag], np.ones(ag.sum(), int)); s4 = stat(e4); line("О4 Alchemist + голоса ≥1", s4)
    cnt = []
    for _ in range(NRUN):
        z = rng.choice(len(al), ag.sum(), replace=False)
        cnt.append(g1.book(al[z], np.ones(len(z), int)).R.mean())
    print(f"      p против случайного отбора того же числа сигналов: {(np.sum(np.array(cnt) >= s4['R']) + 1) / (NRUN + 1):.3f}")


if __name__ == "__main__":
    main()
