"""Проверка двух вариантов «под наблюдением» на часовой истории 2017–2022 (никогда не смотрели при подборе):
  * fibo-zones H1, порог зигзага 6 ATR (рядом — 3 ATR для сравнения);
  * FVG H1 (зоны hybrid-fvg-limit, как в zonelab2.py).
Входы — те же шесть, что в zonelab.py (лимитка, старое подтверждение, свеча с тенью ×2 стопа ×1/2 свечи).

Данные: часовые бары XAUUSDm Exness (ветка tester-results, run-37736874591/data/bars_XAUUSDm_H1.zip).
Исполнение грубое — по часовым барам вместо минут: бар, задевший и стоп, и цель, — стоп; у лимитки цель
проверяется со следующего бара; спред постоянный 0.25 USD; удержание до 120 часов (5 суток).
Калибровка: тот же грубый движок на 2024 — май 2026 сравнивается с минутным (zonelab.py / zonelab2.py),
чтобы видеть, куда сдвигает результат грубое исполнение.

Запуск:  BARS_H1=путь/к/bars_XAUUSDm_H1.csv IMBFIBO_WORK=... python3 -I h1history.py [--calib]
"""
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'imbfibo'))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from multiprocessing import Pool
import sim
import zonelab as Z
import zonelab2 as Z2

BARS_H1 = os.environ.get('BARS_H1', 'bars_XAUUSDm_H1.csv')
SPREAD_PTS = 250                     # 0.25 USD
RUNS, SUBSET = 200, 4000
HIST = [(str(y), f'{y}-01-01', f'{y + 1}-01-01') for y in range(2017, 2023)]
CALIB = [('2024', '2024-01-01', '2025-01-01'), ('2025', '2025-01-01', '2026-01-01'),
         ('26a', '2026-01-01', '2026-06-01')]


def load(periods, start, end):
    d = pd.read_csv(BARS_H1, usecols=['time', 'open', 'high', 'low', 'close'])
    d['time'] = pd.to_datetime(d['time'], format='%Y.%m.%d %H:%M')
    d = d[(d['time'] >= start) & (d['time'] < end)].sort_values('time').drop_duplicates('time')
    d = d.reset_index(drop=True)
    assert d['time'].iloc[-1] < pd.Timestamp('2026-10-16')
    d['spread'] = SPREAD_PTS
    sim.PERIODS = periods
    sim.FIT = [p[0] for p in periods]
    sim.HOLD = 120
    return sim.build_market(d)


def build(M):
    B = Z.bars_tf(M, 60)
    assert B.n == M.n                                  # база — сами часовые бары
    store = {}
    for name, zs in (('FZ|H1|6ATR', Z.zones_fz(B, 6.0)), ('FZ|H1|3ATR', Z.zones_fz(B, 3.0)),
                     ('FVG|H1', Z2.zones_fvg(B))):
        for mode in Z.MODES:
            store[f'{name}|{mode}'] = Z.trades_of(M, B, zs, mode)
    return store


_G = {}


def work(name):
    tr = [t[:8] for t in _G['S'][name]]
    if len(tr) < 20:
        return name, np.nan, np.nan, np.nan, None
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    sub = tr if len(tr) <= SUBSET else [tr[i] for i in rng.choice(len(tr), SUBSET, replace=False)]
    m = float(np.mean([t[7] for t in sub]))
    rb = sim.random_baseline(_G['M'], sub, RUNS, rng, _G['POOL'])
    mu, sd = float(rb.mean()), float(rb.std())
    return name, m, mu, sd, (rb - mu) / sd


def main():
    calib = '--calib' in sys.argv
    if calib:
        M = load(CALIB, '2023-06-01', '2026-06-01')
    else:
        M = load(HIST, '2016-07-01', '2023-01-01')
    store = build(M)
    rows = []
    for name, tr in store.items():
        r = np.array([t[7] for t in tr])
        w, l = r[r > 0].sum(), -r[r < 0].sum()
        row = dict(test=name, n=len(r), R=r.mean() if len(r) else np.nan, PF=w / l if l > 0 else np.nan,
                   win=(r > 0).mean() if len(r) else np.nan, buy=np.mean([t[3] > 0 for t in tr]) if tr else np.nan,
                   total_R=r.sum())
        for k, (p, _, _) in enumerate(sim.PERIODS):
            rp = np.array([t[7] for t in tr if t[1] == k])
            row[f'n_{p}'], row[f'R_{p}'] = len(rp), rp.mean() if len(rp) else np.nan
        row['years_pos'] = sum(1 for k in range(len(sim.PERIODS)) if row[f'R_{sim.PERIODS[k][0]}'] > 0)
        rows.append(row)
    df = pd.DataFrame(rows)
    _G.update(S=store, M=M, POOL=sim.make_pool(M))
    with Pool(4) as p:
        res = p.map(work, list(store), chunksize=1)
    rd = pd.DataFrame([dict(test=n, rand=mu, sd=sd, z=(m - mu) / sd) for n, m, mu, sd, _ in res])
    ok = [r[4] for r in res if r[4] is not None]
    maxz = np.vstack(ok).max(axis=0)
    df = df.merge(rd, on='test')
    # p без поправки — доля прогонов случайных входов со средним не хуже; с поправкой — по максимуму z
    zs = {r[0]: r[4] for r in res if r[4] is not None}
    df['p'] = [((np.sum(zs[t] >= z) + 1) / (len(zs[t]) + 1)) if t in zs and np.isfinite(z) else np.nan
               for t, z in zip(df.test, df.z)]
    df['p_adj'] = [(np.sum(maxz >= z) + 1) / (len(maxz) + 1) if np.isfinite(z) else np.nan for z in df.z]
    out = os.path.join(sim.SP, 'h1history_calib.csv' if calib else 'h1history.csv')
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 100, 'display.max_columns', 40)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
