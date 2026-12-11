"""Добавка №5 (docs/idea-wick-confirm.md): вход от зоны после свечи касания с тенью — сравнение входов на одних
и тех же зонах ботов. Этап 1 — фибо-боты: fibo-zones (волны ATR-зигзага) и hybrid-fibo-day (прошлый день, Азия).

Исполнение по M1 Bid; спред, своп покупок, проскальзывание стопа 0.2 USD — ядро ../imbfibo/sim.py.
Данные строго до 2026-10-15 (холдаут не загружается, assert).

Зоны (как в ботах, Include/Levels/FiboWave.mqh, FiboZones.mqh, hybrid-fibo-day):
  FZ — fibo-zones: при подтверждении точки разворота диапазон = последняя волна; зоны: откат 0.382–0.5 по
       направлению волны, 1.212–1.272 и 1.618–1.762 за диапазоном сверху (продажа) и снизу (покупка);
       цель — граница диапазона. Зоны живут до следующей точки. Откат текущей волны (слот 7) не берём.
       ТФ M5 / M15 / M30 / H1, порог зигзага 3 и 6 ATR(14).
  FD — fibo-day: диапазон прошлого дня (зоны весь день) или Азии 00–07 (зоны с 07:00 до конца дня), те же
       зоны; ТФ свечи подтверждения M5 / M15.
  Зона не торгуется, если на момент появления цена уже за её ближним краем. Одна сделка на зону.

Входы (свечи — рабочий ТФ; для продажи от зоны сверху, покупка — зеркально):
  LIM   — лимитка на ближнем крае (как сейчас по умолчанию);
  OLD   — старое подтверждение (ZoneOrdersConfirm): касание зоны, затем любая свеча закрылась обратно ниже
          ближнего края → вход по открытию следующей; стоп за дальним краем или экстремумом касания;
  NEW1  — правило владельца: первая свеча касания (предыдущая закрылась ниже ближнего края, эта дошла до него),
          её тело закрылось ниже ВЕРХНЕЙ (дальней) линии зоны → вход по открытию следующей свечи; закрылась
          выше — ждём следующего касания;
  NEW2  — то же, но ждём ещё одну свечу: если она тоже не закрылась за дальней линией и не задела стоп —
          вход по открытию третьей.
Стоп: SF — за дальним краем зоны + 0.3 USD; SW — за тенью свечи касания + 0.3 USD (только NEW).
Расстояние стопа у всех входов: не меньше 1 USD (MinSLPoints ботов), не больше 2 ATR(14) рабочего ТФ
(больше — статичный стоп 2 ATR). Тейк — цель зоны. Удержание до 5 суток.

Эталон — случайные входы (sim.random_baseline): то же направление, стоп и тейк в USD, период и час; 100
прогонов, подвыборка до 4000 сделок. Поправка на перебор — максимум z по всем тестам.

Запуск:  BARS_M1=... IMBFIBO_WORK=... python3 -I zonelab.py [--selftest | --year2023]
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
from gann_grid import zigzag

SP = sim.SP
BUF = 0.3
MIN_S = 1.0
MAX_ATR = 2.0
RUNS, SUBSET = 100, 4000
RETR = (0.382, 0.5)
EXTS = ((1.212, 1.272), (1.618, 1.762))
MODES = ('LIM', 'OLD', 'NEW1-SF', 'NEW1-SW', 'NEW2-SF', 'NEW2-SW')
FZ_CFG = [(tf, m) for tf in (5, 15, 30, 60) for m in (3.0, 6.0)]
FD_CFG = [(src, tf) for src in ('day', 'asia') for tf in (5, 15)]


def load(year2023=False):
    if year2023:
        sim.PERIODS = [('2023', '2023-01-01', '2024-01-01')] + sim.PERIODS
    d = pd.read_csv(sim.BARS, usecols=['time', 'open', 'high', 'low', 'close', 'spread'])
    d['time'] = pd.to_datetime(d['time'], format='%Y.%m.%d %H:%M')
    d = d[d['time'] < sim.CUTOFF].sort_values('time').drop_duplicates('time').reset_index(drop=True)
    assert d['time'].iloc[-1] < pd.Timestamp('2026-10-16')
    return sim.build_market(d)


def bars_tf(M, tf):
    """Свечи ТФ из минуток: индексы первой минуты st, конца en (искл.), OHLC, ATR(14) простой."""
    t = pd.to_datetime(M.t).floor(f'{tf}min').to_numpy()
    chg = np.r_[True, t[1:] != t[:-1]]
    st = np.flatnonzero(chg)
    en = np.r_[st[1:], M.n]
    B = types.SimpleNamespace(st=st, en=en, n=len(st), t=t[st])
    B.o = M.o[st]
    B.c = M.c[en - 1]
    B.h = np.maximum.reduceat(M.h, st)
    B.l = np.minimum.reduceat(M.l, st)
    pc = np.r_[B.c[0], B.c[:-1]]
    tr = np.maximum(B.h - B.l, np.maximum(abs(B.h - pc), abs(B.l - pc)))
    B.atr = pd.Series(tr).rolling(14).mean().to_numpy().copy()
    B.tf = tf
    return B


def zones_from_range(hi, lo, wave_up, k0, k1, out):
    """Зоны одного диапазона: (dir, near, far, tp, k0, k1, тип)."""
    R = hi - lo
    if R <= 0:
        return
    a, b = RETR
    if wave_up:
        out.append((1, hi - a * R, hi - b * R, hi, k0, k1, 'retr'))
    else:
        out.append((-1, lo + a * R, lo + b * R, lo, k0, k1, 'retr'))
    for q, (a, b) in enumerate(EXTS):
        out.append((-1, lo + a * R, lo + b * R, hi, k0, k1, f'ext{q + 1}up'))
        out.append((1, hi - a * R, hi - b * R, lo, k0, k1, f'ext{q + 1}dn'))


def zones_fz(B, mult):
    pts = zigzag(B.t, B.h, B.l, mult * B.atr, np.timedelta64(B.tf, 'm'))
    conf = np.array([p[3] for p in pts], dtype='datetime64[ns]')
    act = np.searchsorted(B.t, conf)            # первая свеча после подтверждения
    out = []
    for j in range(1, len(pts)):
        k0 = int(act[j])
        k1 = int(act[j + 1]) if j + 1 < len(pts) else B.n
        if k0 >= B.n or k1 <= k0:
            continue
        p0, p1 = pts[j - 1][1], pts[j][1]
        zones_from_range(max(p0, p1), min(p0, p1), pts[j - 1][0] == -1, k0, k1, out)
    return out


def zones_fd(M, B, src):
    tm = pd.to_datetime(M.t)
    day = tm.normalize().to_numpy()
    hr = M.hour
    days = np.unique(day)
    bday = pd.to_datetime(B.t).normalize().to_numpy()
    bhr = pd.to_datetime(B.t).hour.to_numpy()
    out = []
    first = np.searchsorted(day, days)
    last = np.r_[first[1:], M.n]
    for q in range(len(days)):
        if src == 'day':
            if q == 0:
                continue
            a, z = first[q - 1], last[q - 1]
            ks = np.flatnonzero(bday == days[q])
        else:
            m = np.arange(first[q], last[q])
            m = m[hr[m] < 7]
            if len(m) < 300:
                continue
            a, z = m[0], m[-1] + 1
            ks = np.flatnonzero((bday == days[q]) & (bhr >= 7))
        if len(ks) < 2:
            continue
        seg_h, seg_l = M.h[a:z], M.l[a:z]
        hi, lo = seg_h.max(), seg_l.min()
        up = int(np.argmin(seg_l)) < int(np.argmax(seg_h))
        zones_from_range(hi, lo, up, int(ks[0]), int(ks[-1]) + 1, out)
    return out


def clampd(d, atr):
    hi = MAX_ATR * atr if np.isfinite(atr) and atr > 0 else np.inf
    return min(max(d, MIN_S), max(hi, MIN_S))


def tp_price(tp, e, dirn, d):
    """Цель зоны: цена или ('rr', X) — X × стоп от входа."""
    if isinstance(tp, tuple):
        return e + dirn * tp[1] * d
    return tp


def market_trade(M, B, k, dirn, stop_raw, tp, atr):
    """Вход по открытию свечи k; стоп stop_raw (цена) с ограничениями; None — вход невозможен."""
    if k >= B.n:
        return None
    i = B.st[k]
    e = M.o[i]
    d = dirn * (e - stop_raw)
    if d <= 0:
        return None
    d = clampd(d, atr)
    tp = tp_price(tp, e, dirn, d)
    if dirn * (tp - e) <= 0:
        return None
    stop = e - dirn * d
    r = sim.manage(M, i, i, dirn, e, stop, tp, d)
    if r is None:
        return None
    return (i, int(M.period[i]), int(M.hour[i]), dirn, e, stop, tp, r)


def run_zone(M, B, z, mode):
    dirn, near, far, tp, k0, k1, _ = z
    if k0 < 1 or dirn * (B.c[k0 - 1] - near) <= 0:
        return None                                 # цена уже за ближним краем
    atr = B.atr[k0 - 1]
    if mode == 'LIM':
        d = clampd(dirn * (near - far) + BUF, atr)
        tp = tp_price(tp, near, dirn, d)
        r = sim.run_limit(M, B.st[k0], B.en[k1 - 1], dirn, near, near - dirn * d, tp)
        if r is None:
            return None
        fi, R = r
        return (fi, int(M.period[fi]), int(M.hour[fi]), dirn, near, near - dirn * d, tp, R)
    lowx = B.l if dirn > 0 else B.h                 # сторона касания
    if mode == 'OLD':
        touched, ext = False, None
        for k in range(k0, k1):
            if dirn * (lowx[k] - near) <= 0:
                ext = lowx[k] if not touched else (min(ext, lowx[k]) if dirn > 0 else max(ext, lowx[k]))
                touched = True
            if touched and dirn * (B.c[k] - near) > 0:
                farp = min(far, ext) if dirn > 0 else max(far, ext)
                return market_trade(M, B, k + 1, dirn, farp - dirn * BUF, tp, B.atr[k])
        return None
    n_wait = 1 if mode.startswith('NEW1') else 2
    wick = mode.endswith('SW')
    k = k0
    while k < k1:
        touch = dirn * (B.c[k - 1] - near) > 0 and dirn * (lowx[k] - near) <= 0
        if not touch or dirn * (B.c[k] - far) <= 0:
            k += 1
            continue
        stop_raw = (lowx[k] if wick else far) - dirn * BUF
        if n_wait == 2:
            k2 = k + 1
            if k2 >= B.n:
                return None
            d0 = clampd(dirn * (B.c[k] - stop_raw), B.atr[k])
            if dirn * (B.c[k2] - far) <= 0 or dirn * (lowx[k2] - (B.c[k] - dirn * d0)) <= 0:
                k = k2
                continue
            return market_trade(M, B, k2 + 1, dirn, stop_raw, tp, B.atr[k2])
        return market_trade(M, B, k + 1, dirn, stop_raw, tp, B.atr[k])
    return None


def build(M):
    store = {}
    for tf, mult in FZ_CFG:
        B = bars_tf(M, tf)
        zs = zones_fz(B, mult)
        for mode in MODES:
            store[f'FZ|M{tf}|{mult:g}ATR|{mode}'] = trades_of(M, B, zs, mode)
        print(f'FZ M{tf} {mult:g} ATR: зон {len(zs)}', flush=True)
    for src, tf in FD_CFG:
        B = bars_tf(M, tf)
        zs = zones_fd(M, B, src)
        for mode in MODES:
            store[f'FD|{src}|M{tf}|{mode}'] = trades_of(M, B, zs, mode)
        print(f'FD {src} M{tf}: зон {len(zs)}', flush=True)
    return store


def trades_of(M, B, zs, mode):
    out = []
    for z in zs:
        x = run_zone(M, B, z, mode)
        if x and M.period[x[0]] >= 0:
            out.append(x + (z[6],))
    return out


def kelly(r):
    w, l = r[r > 0], -r[r < 0]
    if len(w) == 0 or len(l) == 0:
        return np.nan
    p, b = len(w) / len(r), w.mean() / l.mean()
    return p - (1 - p) / b


def table(store):
    rows = []
    for name, tr in store.items():
        st = sim.stats([t[:8] for t in tr])
        fit = np.array([t[7] for t in tr if sim.PERIODS[t[1]][0] in sim.FIT])
        w, l = fit[fit > 0].sum(), -fit[fit < 0].sum()
        row = dict(test=name, n_fit=len(fit), R_fit=fit.mean() if len(fit) else np.nan,
                   PF_fit=w / l if l > 0 else np.nan, win_fit=(fit > 0).mean() if len(fit) else np.nan,
                   buy=np.mean([t[3] > 0 for t in tr]) if tr else np.nan)
        for p, _, _ in sim.PERIODS:
            n, m, pf, wr = st[p]
            row[f'n_{p}'], row[f'R_{p}'] = n, m
        rows.append(row)
    return pd.DataFrame(rows)


def by_zone(store):
    rows = []
    for name, tr in store.items():
        for zt in sorted({t[8] for t in tr}):
            r = np.array([t[7] for t in tr if t[8] == zt and sim.PERIODS[t[1]][0] in sim.FIT])
            r26 = np.array([t[7] for t in tr if t[8] == zt and sim.PERIODS[t[1]][0] == '26b'])
            if len(r):
                rows.append(dict(test=name, zone=zt, n_fit=len(r), R_fit=r.mean(), n_26b=len(r26),
                                 R_26b=r26.mean() if len(r26) else np.nan))
    return pd.DataFrame(rows)


_G = {}


def work(name):
    tr = [t[:8] for t in _G['S'][name]]
    fit = [t for t in tr if sim.PERIODS[t[1]][0] in sim.FIT]
    if len(fit) < 20:
        return name, np.nan, np.nan, np.nan, None
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    sub = fit if len(fit) <= SUBSET else [fit[i] for i in rng.choice(len(fit), SUBSET, replace=False)]
    m = float(np.mean([t[7] for t in sub]))
    rb = sim.random_baseline(_G['M'], sub, RUNS, rng, _G['POOL'])
    mu, sd = float(rb.mean()), float(rb.std())
    return name, m, mu, sd, (rb - mu) / sd


def main():
    t0 = time.time()
    y23 = '--year2023' in sys.argv
    M = load(y23)
    store = build(M)
    print(f'тестов: {len(store)}; сделки за {time.time() - t0:.0f}с', flush=True)
    df = table(store)
    bz = by_zone(store)
    tag = '_2023' if y23 else ''
    bz.to_csv(os.path.join(SP, f'zonelab_byzone{tag}.csv'), index=False)
    if not y23:
        _G.update(S=store, M=M, POOL=sim.make_pool(M))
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
        pickle.dump(store, open(os.path.join(SP, 'zonelab_trades.pkl'), 'wb'))
    df.to_csv(os.path.join(SP, f'zonelab_grid{tag}.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 300, 'display.max_columns', 40)
    print(df.round(3).to_string(index=False))
    print(f'готово за {time.time() - t0:.0f}с')


def selftest():
    """Синтетика на одной зоне продажи 110–112, цель 100, ТФ = 1 минута."""
    def mk(rows):
        n = len(rows)
        M = types.SimpleNamespace(n=n)
        M.o, M.h, M.l, M.c = (np.array([r[x] for r in rows], float) for x in range(4))
        M.spr = np.zeros(n)
        M.nights = np.zeros(n)
        M.period = np.zeros(n, int)
        M.hour = np.zeros(n, int)
        M.t = (np.datetime64('2024-01-01T00:00') + np.arange(n) * np.timedelta64(1, 'm')).astype('datetime64[ns]')
        return M
    old = sim.SLIP
    sim.SLIP = 0.0
    z = (-1, 110.0, 112.0, 100.0, 1, 8, 'x')
    # касание с тенью: максимум 111.5, закрытие 109.5 (ниже верхней линии) -> вход по открытию следующей 109.4
    rows = [(108, 108.5, 107.5, 108), (108, 111.5, 107.9, 109.5), (109.4, 109.6, 104, 105), (105, 105, 99, 99.5),
            (99.5, 100, 99, 99.5), (99.5, 100, 99, 99.5), (99.5, 100, 99, 99.5), (99.5, 100, 99, 99.5)]
    M = mk(rows)
    B = bars_tf(M, 1)
    B.atr[:] = 10.0
    t = run_zone(M, B, z, 'NEW1-SF')
    assert t and abs(t[4] - 109.4) < 1e-9 and abs(t[5] - 112.3) < 1e-9 and t[7] > 0, t
    t = run_zone(M, B, z, 'NEW1-SW')
    assert abs(t[5] - 111.8) < 1e-9, t                         # за тенью 111.5 + 0.3
    # закрытие выше верхней линии (112.5) -> пропуск касания, ждём следующего
    rows2 = [(108, 108.5, 107.5, 108), (108, 113, 107.9, 112.5), (112.5, 113, 108, 108.5), (108.5, 109, 108, 108.6),
             (108.6, 111, 108.5, 109), (109, 109.2, 101, 101.5), (101.5, 101.5, 99, 99.5), (99.5, 100, 99, 99.5)]
    M = mk(rows2)
    B = bars_tf(M, 1)
    B.atr[:] = 10.0
    t = run_zone(M, B, z, 'NEW1-SF')
    assert t and t[0] == 5, t                                   # вход по открытию свечи 5 после касания на 4
    # цена уже над зоной в момент появления -> зона не торгуется
    M = mk([(113, 113, 112.5, 113)] + rows[1:])
    B = bars_tf(M, 1)
    B.atr[:] = 10.0
    assert run_zone(M, B, z, 'NEW1-SF') is None and run_zone(M, B, z, 'LIM') is None
    sim.SLIP = old
    print('selftest OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()
