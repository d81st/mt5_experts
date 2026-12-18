"""Добавка №5, этап 2: те же шесть входов (zonelab.py) на зонах остальных ботов с зонами или уровнями.

Зоны (dir, ближний край, дальний край, цель, первая свеча, конец, тип), как в ботах:
  IMB — hybrid-imbalance-fibo (Levels/ImbalanceCandle): свеча ≥ 1 ATR(10), тело ≥ 0.6, гэп от закрытия до
        экстремума предыдущей ≥ 0.2 ATR; зоны: откат 0.5–0.382 внутри свечи (по направлению свечи) и
        1.212–1.272, 1.618–1.762 за концом свечи (на разворот), цель — конец свечи; живут до следующей
        имбаланс-свечи. ТФ M15 (по умолчанию) и H1.
  FVG — hybrid-fvg-limit (Levels/FvgGaps): разрыв по трём свечам ≥ 0.2 ATR(14), зона — разрыв, работает с
        возраста 10 до 50 свечей, если до этого цена не прошла его насквозь; цель — 10R (как в боте).
        Выбор «3 ближайших в каждую сторону» и срок лимитки 20 свечей не повторяем — берём все разрывы.
        ТФ H1 (по умолчанию) и M15.
  LIQ — liq-grab, уровни RangeSweep: максимум / минимум прошлого дня (весь день) и Азии 00–07 (с 07:00 до
        конца дня); зона — линия (ближний = дальний край); продажа от максимума, покупка от минимума; цель
        2R (как в боте). ТФ M3 (по умолчанию) и M15. Режим цепочки экстремумов (LEVEL_STREAK) не берём.
  ENG — engulfing (Triggers/EngulfingPattern, настройки бота): поглощение r2 свечой r1; зона — от 50 % тела
        r1 до экстремума двух свечей; ждём 2 свечи (MaxBarsToWait); цель 1.5R. Фильтр тренда бота не
        берём. ТФ M1 (по умолчанию) и M15.
  CRT — crt-bot (Levels/CrtDetector, перенос 2026-12-18): тройка свечей prev / imb / doji, все пять паттернов
        (TrueRB, InsideWick, ghostTrueRB, ghostInsideWick, bareImbalance), настройки бота по умолчанию;
        сделка против имбаланса; ближний край — уровень входа бота (CrtEntryPrice, InsideWick — экстремум
        имбаланса), дальний — экстремум имбаланса и доджи (за ним стоп бота), цель — CrtStopTarget (тень доджи
        или край тела имбаланса, не ближе 1R от уровня); ждём 2 свечи (MaxBarsToWait). Фильтр тренда не берём.
        ТФ M1 (по умолчанию) и M15. Запуск отдельно: --only=CRT.

Остальное (входы, стопы, ограничения 1 USD … 2 ATR, эталон, поправка на перебор) — как в zonelab.py.
Запуск:  BARS_M1=... IMBFIBO_WORK=... python3 -I zonelab2.py [--year2023] [--only=CRT]
"""
import os
import sys
import time
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'imbfibo'))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from multiprocessing import Pool
import sim
import zonelab as Z

CFG = [('IMB', 15), ('IMB', 60), ('FVG', 60), ('FVG', 15), ('LIQday', 3), ('LIQday', 15),
       ('LIQasia', 3), ('LIQasia', 15), ('ENG', 1), ('ENG', 15), ('CRT', 1), ('CRT', 15)]
CRT_CFG = dict(imb_body=0.40, doji_thr=0.35, doji_imb_size=0.40, doji_imb_range=1.00, open_tol=0.01, bare_tol=0.05)


def crt_detect(p, m, dj, c=CRT_CFG):
    """Перенос CrtDetectorDetect (все флаги паттернов включены). p, m, dj — (o, h, l, c) свечей prev, imb, doji.
    Возврат (имя паттерна, imbDir) или None."""
    io, ih, il, ic = m
    do, dh, dl, dc = dj
    ir, dr = ih - il, dh - dl
    if ir <= 0 or dr <= 0:
        return None
    ib = abs(ic - io)
    if ib / ir < c['imb_body']:
        return None
    idir = 1 if ic > io else (-1 if ic < io else 0)
    db = abs(dc - do)
    if db / dr >= c['doji_thr']:
        return None
    if ib <= 0:
        return None
    if db / ib >= c['doji_imb_size'] or dr >= ir * c['doji_imb_range']:
        return None
    if abs(do - ic) > c['open_tol'] * ib:
        return None
    dlo, dhi = min(do, dc), max(do, dc)
    if not (dlo > il and dhi < ih):
        return None
    tol = c['open_tol'] * ib
    inside = dlo >= min(io, ic) - tol and dhi <= max(io, ic) + tol
    breakout = (dh > ih) if idir == 1 else ((dl < il) if idir == -1 else False)
    if breakout:
        bare = (ih - max(io, ic)) if idir == 1 else (min(io, ic) - il)
        if bare <= c['bare_tol'] * ib:
            return 'bareImbalance', idir
        return ('TrueRB' if inside else 'InsideWick'), idir
    if dh <= ih and dl >= il:
        return ('ghostTrueRB' if inside else 'ghostInsideWick'), idir
    return None


def crt_levels(m, dj, idir, name):
    """CrtEntryPrice (InsideWick — экстремум имбаланса) и цель CrtStopTarget без ограничений стопа."""
    io, ih, il, ic = m
    do, dh, dl, dc = dj
    if name.startswith('ghost') or name == 'InsideWick':
        entry = ih if idir == 1 else il
    else:
        entry = ic
    mid = (max(io, ic) + min(io, ic)) / 2
    if idir == 1:                                       # бычий имбаланс → продажа
        far = max(ih, dh)
        tp = dl if (min(do, dc) - dl > 0 and dl <= mid) else min(io, ic)
        d = far - entry
        if entry - tp < d:
            tp = entry - d
    else:
        far = min(il, dl)
        tp = dh if (dh - max(do, dc) > 0 and dh >= mid) else max(io, ic)
        d = entry - far
        if tp - entry < d:
            tp = entry + d
    return entry, far, tp


def zones_crt(B):
    out = []
    o, h, l, c = B.o, B.h, B.l, B.c
    for k in range(2, B.n - 1):
        m, dj = (o[k - 1], h[k - 1], l[k - 1], c[k - 1]), (o[k], h[k], l[k], c[k])
        r = crt_detect((o[k - 2], h[k - 2], l[k - 2], c[k - 2]), m, dj)
        if r is None or r[1] == 0:
            continue
        name, idir = r
        entry, far, tp = crt_levels(m, dj, idir, name)
        if (far - entry) * (-idir) > 0:                # дальний край не может быть перед уровнем входа
            continue
        out.append((-idir, entry, far, tp, k + 1, min(k + 3, B.n), name))
    return out


def atr_n(B, n):
    pc = np.r_[B.c[0], B.c[:-1]]
    tr = np.maximum(B.h - B.l, np.maximum(abs(B.h - pc), abs(B.l - pc)))
    return pd.Series(tr).rolling(n).mean().to_numpy()


def zones_imb(B):
    a10 = atr_n(B, 10)
    ks = []
    for k in range(11, B.n - 1):
        atr = a10[k - 1]
        R = B.h[k] - B.l[k]
        if not (atr > 0) or R <= 0 or B.c[k] == B.o[k]:
            continue
        if R < atr or abs(B.c[k] - B.o[k]) < 0.6 * R:
            continue
        d = 1 if B.c[k] > B.o[k] else -1
        gap = B.c[k] - B.h[k - 1] if d == 1 else B.l[k - 1] - B.c[k]
        if gap > 0 and gap >= 0.2 * atr:
            ks.append((k, d))
    out = []
    for q, (k, d) in enumerate(ks):
        k0 = k + 1
        k1 = ks[q + 1][0] + 1 if q + 1 < len(ks) else B.n
        hi, lo = B.h[k], B.l[k]
        W = hi - lo
        start, end = (lo, hi) if d == 1 else (hi, lo)
        # откат внутрь: фибо 0 — начало, 1 — конец; зона 0.5 (ближний) – 0.382 (дальний), цель — конец
        out.append((d, start + 0.5 * (end - start), start + 0.382 * (end - start), end, k0, k1, 'retr'))
        for j, (a, b) in enumerate(Z.EXTS):
            # за концом свечи, на разворот; цель — конец свечи (линия 1)
            near, far = start + a * (end - start), start + b * (end - start)
            out.append((-d, near, far, end, k0, k1, f'ext{j + 1}'))
    return out


def zones_fvg(B):
    atr = B.atr
    out = []
    for k in range(2, B.n):
        a = atr[k]
        if not (a > 0):
            continue
        if B.l[k] > B.h[k - 2] and B.l[k] - B.h[k - 2] >= 0.2 * a:
            d, near, far = 1, B.l[k], B.h[k - 2]
        elif B.h[k] < B.l[k - 2] and B.l[k - 2] - B.h[k] >= 0.2 * a:
            d, near, far = -1, B.h[k], B.l[k - 2]
        else:
            continue
        k0, k1 = k + 11, min(k + 51, B.n)
        if k0 >= k1:
            continue
        # до возраста 10 цена не должна пройти разрыв насквозь
        seg = B.l[k + 1:k0] if d == 1 else B.h[k + 1:k0]
        if len(seg) and (seg.min() <= far if d == 1 else seg.max() >= far):
            continue
        out.append((d, near, far, ('rr', 10.0), k0, k1, 'bull' if d == 1 else 'bear'))
    return out


def zones_liq(M, B, src):
    out = []
    day = pd.to_datetime(M.t).normalize().to_numpy()
    days = np.unique(day)
    first = np.searchsorted(day, days)
    last = np.r_[first[1:], M.n]
    bt = pd.to_datetime(B.t)
    bday, bhr = bt.normalize().to_numpy(), bt.hour.to_numpy()
    for q in range(len(days)):
        if src == 'day':
            if q == 0:
                continue
            a, z = first[q - 1], last[q - 1]
            ks = np.flatnonzero(bday == days[q])
        else:
            m = np.arange(first[q], last[q])
            m = m[M.hour[m] < 7]
            if len(m) < 300:
                continue
            a, z = m[0], m[-1] + 1
            ks = np.flatnonzero((bday == days[q]) & (bhr >= 7))
        if len(ks) < 2:
            continue
        hi, lo = M.h[a:z].max(), M.l[a:z].min()
        k0, k1 = int(ks[0]), int(ks[-1]) + 1
        out.append((-1, hi, hi, ('rr', 2.0), k0, k1, 'high'))
        out.append((1, lo, lo, ('rr', 2.0), k0, k1, 'low'))
    return out


def zones_eng(B):
    out = []
    o, c, h, l = B.o, B.c, B.h, B.l
    for k in range(1, B.n - 1):
        b1, b2 = abs(c[k] - o[k]), abs(c[k - 1] - o[k - 1])
        r1, r2 = h[k] - l[k], h[k - 1] - l[k - 1]
        if b1 <= 0 or b2 <= 0 or r1 <= 0 or r2 <= 0:
            continue
        if b1 / r1 < 0.4 or b2 / r2 < 0.2 or b2 / b1 < 0.3 or b1 <= b2:
            continue
        if abs(o[k] - c[k - 1]) > 0.1:                     # RBOpenCloseTolerancePoints = 100 пунктов
            continue
        bull1, bull2 = c[k] > o[k], c[k - 1] > o[k - 1]
        if bull1 == bull2 or c[k - 1] == o[k - 1]:
            continue
        if min(o[k], c[k]) > min(o[k - 1], c[k - 1]) or max(o[k], c[k]) < max(o[k - 1], c[k - 1]):
            continue
        d = 1 if bull1 else -1
        mid = (o[k] + c[k]) / 2
        far = min(l[k], l[k - 1]) if d == 1 else max(h[k], h[k - 1])
        out.append((d, mid, far, ('rr', 1.5), k + 1, min(k + 3, B.n), 'eng'))
    return out


def build(M):
    store = {}
    only = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--only=')]
    for src, tf in CFG:
        if only and src not in only:
            continue
        if not only and src == 'CRT':
            continue                                    # CRT добавлен позже — отдельный прогон --only=CRT
        B = Z.bars_tf(M, tf)
        if src == 'IMB':
            zs = zones_imb(B)
        elif src == 'FVG':
            zs = zones_fvg(B)
        elif src.startswith('LIQ'):
            zs = zones_liq(M, B, src[3:])
        elif src == 'CRT':
            zs = zones_crt(B)
        else:
            zs = zones_eng(B)
        for mode in Z.MODES:
            store[f'{src}|M{tf}|{mode}'] = Z.trades_of(M, B, zs, mode)
        print(f'{src} M{tf}: зон {len(zs)}', flush=True)
    return store


def main():
    t0 = time.time()
    y23 = '--year2023' in sys.argv
    M = Z.load(y23)
    store = build(M)
    print(f'тестов: {len(store)}; сделки за {time.time() - t0:.0f}с', flush=True)
    df = Z.table(store)
    only = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--only=')]
    tag = ('_' + '_'.join(only) if only else '') + ('_2023' if y23 else '')
    Z.by_zone(store).to_csv(os.path.join(sim.SP, f'zonelab2_byzone{tag}.csv'), index=False)
    if not y23:
        Z._G.update(S=store, M=M, POOL=sim.make_pool(M))
        with Pool(4) as p:
            res = p.map(Z.work, list(store), chunksize=1)
        rd = pd.DataFrame([dict(test=n, R_sub=m, rand=mu, sd=sd, z=(m - mu) / sd) for n, m, mu, sd, _ in res])
        ok = [r[4] for r in res if r[4] is not None]
        maxz = np.vstack(ok).max(axis=0)
        df = df.merge(rd, on='test')
        df['p_adj'] = [(np.sum(maxz >= z) + 1) / (len(maxz) + 1) if np.isfinite(z) else np.nan for z in df.z]
        df['screen'] = ((df[['n_2024', 'n_2025', 'n_26a']] >= 20).all(axis=1)
                        & (df[['R_2024', 'R_2025', 'R_26a']] > 0).all(axis=1))
        print(f'максимум z случайных входов по {len(ok)} тестам: медиана {np.median(maxz):.2f}, '
              f'95-й процентиль {np.quantile(maxz, .95):.2f}')
        pickle.dump(store, open(os.path.join(sim.SP, f'zonelab2{tag}_trades.pkl'), 'wb'))
    df.to_csv(os.path.join(sim.SP, f'zonelab2_grid{tag}.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 300, 'display.max_columns', 40)
    print(df.round(3).to_string(index=False))
    print(f'готово за {time.time() - t0:.0f}с')


if __name__ == '__main__':
    main()
