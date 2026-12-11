"""Идея №4 «зеркальное время» (docs/idea-hour-mirror.md): вход внутри часа по направлению текущей H1-свечи.

Исполнение по M1 Bid; спред, своп покупки, проскальзывание стопа — как в ../imbfibo/sim.py.
Данные строго до 2026-10-15 (холдаут не загружается, assert).

Правила (сетка зафиксирована до прогона):
  Вход   HH  — в ЧЧ:ЧЧ (минута = номер часа);  W5 / W10 — через 5 / 10 минут после открытия часа, но не позже
         ЧЧ:ЧЧ (минута = min(W, ЧЧ)).  Для 00 часов минута 1 (в 00:00 свечи ещё нет).
         Вход по рынку по открытию минуты m (то есть после закрытия минуты m−1). Направление — цена в этот момент
         против открытия часа (выше — buy, ниже — sell, равна — пропуск). Нет минутного бара m — пропуск.
  Стоп   за экстремум свечи с начала часа до момента входа + текущий спред; расстояние ограничено
         [Smin; Smax] × ATR(14) последней закрытой H1-свечи (меньше Smin — стоп расширяется до Smin,
         больше Smax — статичный стоп Smax).  Smin ∈ {0.3, 0.5}, Smax = 1.0.
  Тейк   RR2, RR3;  LQH — максимум (buy) / минимум (sell) предыдущего часа;  LQZ — последний подтверждённый
         поворот ATR-зигзага H1 (1.5 ATR) по ходу сделки.  Ликвидность берётся, если до неё ≥ 2R, иначе RR2.
  Выход  X1 — до стопа или тейка (не дольше 24 ч);  X2 — то же, но если на закрытии следующей H1-свечи сделка в
         плюсе (с учётом спреда) — закрыть.
  D1     off / on (только по тренду структуры D1, len 5, последний закрытый день — tester/tools/structure.py).
  Итого 3 × 2 × 4 × 2 × 2 = 96 тестов.

Эталон — случайные входы: то же направление, те же расстояния стопа и тейка в USD, тот же выход, случайная минута
того же часа суток и того же периода; 100 прогонов, подвыборка до 4000 сделок. Поправка на перебор — максимум z.

Запуск:  BARS_M1=... IMBFIBO_WORK=... python3 -I hourmirror.py [--stops | --grid | --profile | --year2023]
"""
import os
import sys
import time
import types
import pickle
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'imbfibo'))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import pandas as pd
from multiprocessing import Pool
import sim
from structure import structure

SP = sim.SP
CAP = 1440                      # минут: не дольше 24 ч
ENTRIES = ('HH', 'W5', 'W10')
SMINS = (0.3, 0.5)
SMAX = 1.0
TPS = ('RR2', 'RR3', 'LQH', 'LQZ')
EXITS = ('X1', 'X2')
D1S = ('off', 'on')
ZZ_K = 1.5
RUNS, SUBSET = 100, 4000


def load(year2023=False):
    if year2023:
        sim.PERIODS = [('2023', '2023-01-01', '2024-01-01')] + sim.PERIODS
    d = pd.read_csv(sim.BARS, usecols=['time', 'open', 'high', 'low', 'close', 'spread'])
    d['time'] = pd.to_datetime(d['time'], format='%Y.%m.%d %H:%M')
    d = d[d['time'] < sim.CUTOFF].sort_values('time').drop_duplicates('time').reset_index(drop=True)
    assert d['time'].iloc[-1] < pd.Timestamp('2026-10-16')
    M = sim.build_market(d)
    M.minute = d['time'].dt.minute.to_numpy()
    M.d = d
    return M


def zigzag_last(H, k_mult):
    """Последний подтверждённый максимум и минимум ATR-зигзага H1 на момент закрытия каждой свечи."""
    n = H.n
    last_hi = np.full(n, np.nan)
    last_lo = np.full(n, np.nan)
    d, hi, lo = 0, H.h[0], H.l[0]
    ch, cl = np.nan, np.nan
    for i in range(1, n):
        th = k_mult * H.atr[i] if np.isfinite(H.atr[i]) else np.nan
        if np.isfinite(th):
            if d >= 0:
                hi = max(hi, H.h[i])
                if hi - H.l[i] >= th and d != -1:
                    ch = hi; d = -1; lo = H.l[i]
            if d <= 0:
                lo = min(lo, H.l[i])
                if H.h[i] - lo >= th and d != 1:
                    cl = lo; d = 1; hi = H.h[i]
        last_hi[i], last_lo[i] = ch, cl
    return last_hi, last_lo


def d1_trend(M, H):
    """Тренд структуры D1 (len 5) последнего закрытого дня — на каждую H1-свечу."""
    d = M.d.set_index('time')
    D1 = d.resample('1D').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    tr, _ = structure(D1, 5)
    s = pd.Series(tr, index=D1.index + pd.Timedelta('1D'))
    ht = pd.to_datetime(M.t[H.st])
    return s.reindex(ht, method='ffill').fillna(0).astype(int).to_numpy()


def entry_minute(kind, hh):
    if kind == 'HH':
        m = hh
    else:
        m = min(int(kind[1:]), hh)
    return max(m, 1)


def setups(M, H, minute_of):
    """Кандидаты входа. minute_of(hh) — минута входа. Возвращает массивы по свечам k."""
    out = []
    for k in range(20, H.n - 2):
        st, en = H.st[k], H.en[k]
        hh = int(M.hour[st])
        if not np.isfinite(H.atr[k - 1]):
            continue
        m = minute_of(hh)
        rel = np.flatnonzero(M.minute[st:en] == m)
        if len(rel) == 0:
            continue
        i = st + int(rel[0])
        if i == st or M.period[i] < 0:
            continue
        e = M.o[i]
        dirn = int(np.sign(e - H.o[k]))
        if dirn == 0:
            continue
        ext = M.l[st:i].min() if dirn > 0 else M.h[st:i].max()
        raw = dirn * (e - ext) + M.spr[i]
        out.append((k, i, dirn, e, raw, H.atr[k - 1]))
    return out


def run(M, i, dirn, entry, stop, tp, risk, j_chk=None):
    """Позиция от открытия бара i. j_chk — индекс бара, на закрытии которого проверяется плюс (X2)."""
    j1 = min(i + CAP, M.n)
    lo, hi = M.l[i:j1], M.h[i:j1]
    if dirn > 0:
        sm, tm = lo <= stop, hi >= tp
    else:
        sm, tm = hi >= stop, lo <= tp
    BIG = 10 ** 9
    s = int(np.argmax(sm)) if sm.any() else BIG
    q = int(np.argmax(tm)) if tm.any() else BIG
    first = min(s, q)
    if j_chk is not None and i <= j_chk < j1 and j_chk - i < first:
        if dirn * (M.c[j_chk] - entry) - M.spr[i] > 0:
            j, ex = j_chk, M.c[j_chk]
            swap = sim.SWAP * (M.nights[j] - M.nights[i]) if dirn > 0 else 0.0
            return (dirn * (ex - entry) - M.spr[i] - swap) / risk
    if s <= q and s < BIG:
        j = i + s
        ex = min(stop, M.o[j]) - sim.SLIP if dirn > 0 else max(stop, M.o[j]) + sim.SLIP
    elif q < BIG:
        j = i + q
        ex = max(tp, M.o[j]) if dirn > 0 else min(tp, M.o[j])
    else:
        j = j1 - 1
        ex = M.c[j]
    swap = sim.SWAP * (M.nights[j] - M.nights[i]) if dirn > 0 else 0.0
    return (dirn * (ex - entry) - M.spr[i] - swap) / risk


def chk_index(M, H, k_of_i, i):
    """Последний бар следующей H1-свечи после свечи, где стоит бар i."""
    k = k_of_i[i]
    return H.en[k + 1] - 1 if k + 1 < H.n else None


def make_trades(M, H, cands, smin, tpk, ex, d1, ctx):
    out = []
    for (k, i, dirn, e, raw, A) in cands:
        if d1 == 'on' and ctx['d1'][k] != dirn:
            continue
        risk = min(max(raw, smin * A), SMAX * A)
        stop = e - dirn * risk
        tp = e + dirn * 2 * risk
        if tpk == 'RR3':
            tp = e + dirn * 3 * risk
        elif tpk in ('LQH', 'LQZ'):
            if tpk == 'LQH':
                lv = H.h[k - 1] if dirn > 0 else H.l[k - 1]
            else:
                lv = ctx['zhi'][k - 1] if dirn > 0 else ctx['zlo'][k - 1]
            if np.isfinite(lv) and dirn * (lv - e) >= 2 * risk:
                tp = lv
        jc = H.en[k + 1] - 1 if ex == 'X2' else None
        r = run(M, i, dirn, e, stop, tp, risk, jc)
        out.append((i, int(M.period[i]), int(M.hour[i]), dirn, e, stop, tp, r))
    return out


def random_baseline(M, H, k_of_i, trades, ex, rng, pool):
    res = np.empty(RUNS)
    for u in range(RUNS):
        rs = []
        for (fi, per, hr, dirn, e, stop, tp, R) in trades:
            p = pool[(per, hr)]
            i = p[rng.integers(len(p))]
            ee = M.o[i]
            rk, rt = abs(e - stop), abs(tp - e)
            jc = H.en[k_of_i[i] + 1] - 1 if ex == 'X2' else None
            rs.append(run(M, i, dirn, ee, ee - dirn * rk, ee + dirn * rt, rk, jc))
        res[u] = np.mean(rs)
    return res


def make_pool(M, H):
    pool = {}
    ok = np.flatnonzero((M.period >= 0) & (np.arange(M.n) < H.st[H.n - 2]))
    for per in range(len(sim.PERIODS)):
        for hr in range(24):
            sel = ok[(M.period[ok] == per) & (M.hour[ok] == hr)]
            if len(sel):
                pool[(per, hr)] = sel
    return pool


def kelly(r):
    w, l = r[r > 0], -r[r < 0]
    if len(w) == 0 or len(l) == 0:
        return np.nan
    p, b = len(w) / len(r), w.mean() / l.mean()
    return p - (1 - p) / b


def context(M, H):
    zhi, zlo = zigzag_last(H, ZZ_K)
    k_of_i = np.repeat(np.arange(H.n), H.en - H.st)
    return dict(zhi=zhi, zlo=zlo, d1=d1_trend(M, H), k_of_i=k_of_i)


def build_all(M, H, ctx):
    store = {}
    for en in ENTRIES:
        cands = setups(M, H, lambda hh, en=en: entry_minute(en, hh))
        for smin in SMINS:
            for tpk in TPS:
                for ex in EXITS:
                    for d1 in D1S:
                        name = f'{en}|S{smin}|{tpk}|{ex}|D1{d1}'
                        store[name] = (ex, make_trades(M, H, cands, smin, tpk, ex, d1, ctx))
    return store


_G = {}


def work(name):
    ex, tr = _G['S'][name]
    fit = [t for t in tr if sim.PERIODS[t[1]][0] in sim.FIT]
    if len(fit) < 20:
        return name, np.nan, np.nan, np.nan, None
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    sub = fit if len(fit) <= SUBSET else [fit[i] for i in rng.choice(len(fit), SUBSET, replace=False)]
    m = float(np.mean([t[7] for t in sub]))
    rb = random_baseline(_G['M'], _G['H'], _G['K'], sub, ex, rng, _G['POOL'])
    mu, sd = float(rb.mean()), float(rb.std())
    return name, m, mu, sd, (rb - mu) / sd


def table(store):
    rows = []
    for name, (ex, tr) in store.items():
        st = sim.stats(tr)
        fit = np.array([t[7] for t in tr if sim.PERIODS[t[1]][0] in sim.FIT])
        row = dict(test=name, n_fit=len(fit), R_fit=fit.mean() if len(fit) else np.nan,
                   win_fit=(fit > 0).mean() if len(fit) else np.nan, kelly=kelly(fit) if len(fit) else np.nan,
                   buy=np.mean([t[3] > 0 for t in tr]) if tr else np.nan)
        for p, _, _ in sim.PERIODS:
            n, mm, pf, wr = st[p]
            row[f'n_{p}'], row[f'R_{p}'] = n, mm
        rows.append(row)
    return pd.DataFrame(rows)


def stops_report(M, H):
    for en in ENTRIES:
        c = setups(M, H, lambda hh, en=en: entry_minute(en, hh))
        x = np.array([raw / A for (_, _, _, _, raw, A) in c])
        q = np.quantile(x, [.1, .25, .5, .75, .9, .99])
        print(f'{en}: сделок-кандидатов {len(c)}; стоп/ATR квантили 10/25/50/75/90/99 %: '
              + ' '.join(f'{v:.2f}' for v in q)
              + f'; < 0.3: {np.mean(x < .3):.0%}, < 0.5: {np.mean(x < .5):.0%}, > 1.0: {np.mean(x > 1):.1%}')


def profile(M, H, ctx):
    """Описательно: средний R по минуте входа m = 1…59 (одна и та же для всех часов), базовый вариант
    S0.3 / RR2 / X1 / D1 off, периоды подбора. Показывает, выделяются ли минуты 5, 10 и вход ЧЧ:ЧЧ."""
    rows = []
    for m in list(range(1, 60)):
        c = setups(M, H, lambda hh, m=m: m)
        tr = make_trades(M, H, c, 0.3, 'RR2', 'X1', 'off', ctx)
        r = np.array([t[7] for t in tr if sim.PERIODS[t[1]][0] in sim.FIT])
        r26 = np.array([t[7] for t in tr if sim.PERIODS[t[1]][0] == '26b'])
        rows.append(dict(minute=m, n=len(r), R_fit=r.mean(), win=(r > 0).mean(), R_26b=r26.mean()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SP, 'hourmirror_profile.csv'), index=False)
    print(df.round(3).to_string(index=False))


def main():
    t0 = time.time()
    y23 = '--year2023' in sys.argv
    M = load(y23)
    H = sim.build_h1(M)
    ctx = context(M, H)
    if '--stops' in sys.argv:
        stops_report(M, H)
        return
    if '--profile' in sys.argv:
        profile(M, H, ctx)
        return
    store = build_all(M, H, ctx)
    print(f'тестов: {len(store)}; сделки построены за {time.time() - t0:.0f}с', flush=True)
    df = table(store)
    if not y23:
        _G.update(S=store, M=M, H=H, K=ctx['k_of_i'], POOL=make_pool(M, H))
        with Pool(4) as p:
            res = p.map(work, list(store), chunksize=1)
        rd = pd.DataFrame([dict(test=n, R_sub=m, rand=mu, sd=sd, z=(m - mu) / sd) for n, m, mu, sd, _ in res])
        ok = [r[4] for r in res if r[4] is not None]
        maxz = np.vstack(ok).max(axis=0)
        df = df.merge(rd, on='test')
        df['p_adj'] = [(np.sum(maxz >= z) + 1) / (len(maxz) + 1) if np.isfinite(z) else np.nan for z in df.z]
        df['screen'] = ((df[['n_2024', 'n_2025', 'n_26a']] >= 20).all(axis=1)
                        & (df[['R_2024', 'R_2025', 'R_26a']] > 0).all(axis=1))
        print(f'максимум z случайных входов по {len(ok)} тестам: медиана {np.median(maxz):.2f}, '
              f'95-й процентиль {np.quantile(maxz, .95):.2f}')
        df.to_csv(os.path.join(SP, 'hourmirror_grid.csv'), index=False)
        pickle.dump(store, open(os.path.join(SP, 'hourmirror_trades.pkl'), 'wb'))
    else:
        df.to_csv(os.path.join(SP, 'hourmirror_2023.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 200, 'display.max_columns', 40)
    print(df.round(3).to_string(index=False))
    print(f'готово за {time.time() - t0:.0f}с')


def selftest():
    def mk(rows, spr=0.0):
        n = len(rows)
        M = types.SimpleNamespace(n=n)
        M.o, M.h, M.l, M.c = (np.array([r[x] for r in rows], float) for x in range(4))
        M.spr = np.full(n, spr)
        M.nights = np.zeros(n)
        return M
    old = sim.SLIP
    sim.SLIP = 0.0
    # sell от 100, стоп 101, тейк 98: тейк
    M = mk([(100, 100.5, 99.5, 99.8), (99.8, 100, 97.5, 98)])
    assert abs(run(M, 0, -1, 100, 101, 98, 1) - 2) < 1e-9
    # бар входа задевает и стоп, и тейк — стоп
    M = mk([(100, 101.2, 97.5, 99)])
    assert abs(run(M, 0, -1, 100, 101, 98, 1) + 1) < 1e-9
    # X2: на закрытии бара 1 в плюсе — выход по закрытию
    M = mk([(100, 100.3, 99.7, 100.1), (100.1, 100.8, 100, 100.6), (100.6, 102.5, 100.5, 102)])
    assert abs(run(M, 0, 1, 100, 99, 102, 1, j_chk=1) - 0.6) < 1e-9
    # X2: в минусе — держим до тейка
    M = mk([(100, 100.3, 99.7, 100.1), (100.1, 100.2, 99.5, 99.6), (99.6, 102.5, 99.5, 102)])
    assert abs(run(M, 0, 1, 100, 99, 102, 1, j_chk=1) - 2) < 1e-9
    # X2: тейк раньше проверки — тейк
    M = mk([(100, 102.1, 99.9, 102), (102, 102.2, 101, 101.5)])
    assert abs(run(M, 0, 1, 100, 99, 102, 1, j_chk=1) - 2) < 1e-9
    sim.SLIP = old
    assert entry_minute('HH', 0) == 1 and entry_minute('HH', 7) == 7 and entry_minute('W5', 3) == 3
    assert entry_minute('W5', 13) == 5 and entry_minute('W10', 8) == 8 and entry_minute('W10', 23) == 10
    print('selftest OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()
