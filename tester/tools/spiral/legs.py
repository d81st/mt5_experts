"""Идея №3 «фигура-спираль» (docs/idea-spiral-triangle.md): исследование без торговли.

Вопрос: повторяется ли фигура, которую рисуют экстремумы цены (отрезки ATR-зигзага), с изменением масштаба,
и предсказывает ли она следующий ход лучше простых правил.

Отрезок j — ход цены между соседними поворотами зигзага, x_j = log(размер в USD). Прогноз x_{i+1} по
отрезкам ≤ i (все они подтверждены к моменту, когда отрезок i+1 уже начался — заглядывания нет).

Прогнозы (сетка зафиксирована до прогона):
  N1  x_{i-1}            — следующий ход равен предыдущему в ту же сторону (эталон);
  N2  x_i                — равен последнему ходу;
  N3  среднее x за 20 последних отрезков;
  SA  спираль по соседним: x_i + (x_i − x_{i−1})        (отношение соседних ходов сохраняется);
  SS  спираль по однонаправленным: x_{i−1} + (x_{i−1} − x_{i−3});
  Fk  повтор фигуры из k отрезков (k = 2…6): отрезок k шагов назад × масштаб, масштаб — средний по k−1
      последним парам «отрезок / отрезок k шагов назад»;
  Ak  аналог (k = 3, 4, 5): среди 300 прошлых отрезков ищем самую похожую по форме фигуру из k−1 отрезков
      (лог-размеры без среднего = форма без масштаба), прогноз — её следующий отрезок в нашем масштабе.
      Отдельно — 20 % случаев с самым похожим совпадением («фигура сошлась»).
Метрики: MAE лог-размера (меньше — лучше), «умение» = 1 − MAE / MAE лучшего из N1–N3;
пробой — доля верных ответов на «следующий ход длиннее текущего» (= цена уйдёт за прошлый экстремум),
против доли самого частого ответа.
Контроль: перемешивание отрезков внутри блоков по 10 (чёт с чётными, нечет с нечётными — направление
и уровень волатильности сохраняются, порядок разрушается), 50 раз.

Таймфреймы M5, M15, M30, H1; порог зигзага 1.5 и 2 ATR(14) своего ТФ. Данные — минутки XAUUSDm строго до
2026-10-15. Периоды: подбор 2024 — май 2026, контроль июнь — 15 октября 2026, 2023 — внешний.

Добавка 2026-12-11 (ось времени): длительность хода в барах своего ТФ, x = log(баров).
  --what=dur    те же прогнозы для длительности следующего хода («пробой» = следующий ход дольше текущего);
  --what=jsize  аналоги J3…J5 по форме из размеров И длительностей — прогноз размера (эталоны N1–N3);
  --what=jdur   то же — прогноз длительности.
  В контроле размер и длительность хода переставляются вместе.

Запуск:  BARS_M1=... python3 -I legs.py [--selftest] [--what=size|dur|jsize|jdur]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import pandas as pd
from gann_grid import zigzag

BARS = os.environ.get('BARS_M1', 'bars_XAUUSDm_M1.csv')
OUT = os.environ.get('SPIRAL_WORK', os.path.join(os.getcwd(), 'work'))
CUTOFF = pd.Timestamp('2026-10-16')
TFS = (5, 15, 30, 60)
THS = (1.5, 2.0)
PERIODS = [('2023', '2023-01-01', '2024-01-01'), ('fit', '2024-01-01', '2026-06-01'),
           ('ctrl', '2026-06-01', '2026-10-16')]
KS_F = (2, 3, 4, 5, 6)
KS_A = (3, 4, 5)
LOOK = 300
NSHUF, BLOCK = 50, 10
WARM = 320


def load():
    d = pd.read_csv(BARS, usecols=['time', 'open', 'high', 'low', 'close'])
    d['time'] = pd.to_datetime(d['time'], format='%Y.%m.%d %H:%M')
    d = d[d['time'] < CUTOFF].sort_values('time').drop_duplicates('time').set_index('time')
    assert d.index[-1] < CUTOFF
    return d


def legs_of(d, tf, k):
    b = d.resample(f'{tf}min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    h, l, c = b['high'].to_numpy(), b['low'].to_numpy(), b['close'].to_numpy()
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    pts = zigzag(b.index.to_numpy(), h, l, k * atr, np.timedelta64(tf, 'm'))
    p = np.array([q[1] for q in pts])
    t_end = pd.to_datetime([q[2] for q in pts[1:]])
    x = np.log(np.abs(np.diff(p)))
    # длительность хода — в барах своего ТФ (ночи и выходные без баров не считаются)
    pos = b.index.get_indexer(pd.to_datetime([q[2] for q in pts]))
    xd = np.log(np.maximum(np.diff(pos), 1))
    per = np.full(len(x), '', dtype=object)
    for name, a, z in PERIODS:
        per[(t_end >= a) & (t_end < z)] = name
    return x, xd, per


def predictions(x):
    """Прогнозы x_{i+1} для i = WARM … n−2. Возвращает dict имя -> массив, плюс сходство аналогов."""
    n = len(x)
    I = np.arange(WARM, n - 1)
    P = {}
    P['N1'] = x[I - 1]
    P['N2'] = x[I]
    cs = np.cumsum(np.r_[0, x])
    P['N3'] = (cs[I + 1] - cs[I - 19]) / 20
    P['SA'] = 2 * x[I] - x[I - 1]
    P['SS'] = 2 * x[I - 1] - x[I - 3]
    for k in KS_F:
        sc = np.mean([x[I - m] - x[I - m - k] for m in range(k - 1)], axis=0)
        P[f'F{k}'] = x[I + 1 - k] + sc
    sim = {}
    for k in KS_A:
        w = k - 1
        # формы всех окон: окно, заканчивающееся на j, — x[j−w+1 … j] без среднего
        W = np.lib.stride_tricks.sliding_window_view(x, w)          # строка s = x[s … s+w−1], конец j = s+w−1
        Wc = W - W.mean(axis=1, keepdims=True)
        pr = np.empty(len(I))
        dist = np.empty(len(I))
        for q, i in enumerate(I):
            v = Wc[i - w + 1]
            js = np.arange(i - LOOK, i - 1)                            # конец прошлого окна j, его следующий j+1 ≤ i−1
            C = Wc[js - w + 1]
            dd = np.sqrt(((C - v) ** 2).sum(axis=1))
            b = int(np.argmin(dd))
            j = js[b]
            pr[q] = x[j + 1] - W[j - w + 1].mean() + W[i - w + 1].mean()
            dist[q] = dd[b]
        P[f'A{k}'] = pr
        sim[f'A{k}'] = dist
    return I, P, sim


def joint_analogs(xs, xd, target):
    """Аналог по форме из размеров И длительностей (k−1 ходов, каждая ось без среднего).
    Прогноз — следующий ход найденной фигуры по оси target ('size' / 'dur') в нашем масштабе."""
    n = len(xs)
    I = np.arange(WARM, n - 1)
    y = xs if target == 'size' else xd
    P, sim = {}, {}
    for k in KS_A:
        w = k - 1
        Ws = np.lib.stride_tricks.sliding_window_view(xs, w)
        Wd = np.lib.stride_tricks.sliding_window_view(xd, w)
        Wy = Ws if target == 'size' else Wd
        F = np.hstack([Ws - Ws.mean(axis=1, keepdims=True), Wd - Wd.mean(axis=1, keepdims=True)])
        pr = np.empty(len(I))
        dist = np.empty(len(I))
        for q, i in enumerate(I):
            v = F[i - w + 1]
            js = np.arange(i - LOOK, i - 1)
            dd = np.sqrt(((F[js - w + 1] - v) ** 2).sum(axis=1))
            b = int(np.argmin(dd))
            j = js[b]
            pr[q] = y[j + 1] - Wy[j - w + 1].mean() + Wy[i - w + 1].mean()
            dist[q] = dd[b]
        P[f'J{k}'] = pr
        sim[f'J{k}'] = dist
    return P, sim


def evaluate(x, per, I, P, sim):
    rows = []
    y = x[I + 1]
    brk = y > x[I]
    for pname, _, _ in PERIODS:
        m = per[I + 1] == pname
        if m.sum() < 50:
            continue
        mae = {k: np.mean(np.abs(v[m] - y[m])) for k, v in P.items()}
        base = min(mae['N1'], mae['N2'], mae['N3'])
        base_rate = max(brk[m].mean(), 1 - brk[m].mean())
        for k, v in P.items():
            acc = np.mean((v[m] > x[I][m]) == brk[m])
            rows.append(dict(period=pname, pred=k, n=int(m.sum()), mae=mae[k], skill=1 - mae[k] / base,
                             brk_acc=acc, brk_base=base_rate))
        for k, dist in sim.items():
            thr = np.quantile(dist[m], 0.2)
            mm = m & (dist <= thr)
            v = P[k]
            mae_t = np.mean(np.abs(v[mm] - y[mm]))
            base_t = min(np.mean(np.abs(P[b][mm] - y[mm])) for b in ('N1', 'N2', 'N3'))
            br = brk[mm]
            rows.append(dict(period=pname, pred=k + 'top', n=int(mm.sum()), mae=mae_t, skill=1 - mae_t / base_t,
                             brk_acc=np.mean((v[mm] > x[I][mm]) == br), brk_base=max(br.mean(), 1 - br.mean())))
    return rows


def shuffle_idx(n, rng):
    """Перестановка ходов внутри блоков по BLOCK (чётные с чётными, нечётные с нечётными)."""
    perm = np.arange(n)
    for s in range(0, n, BLOCK):
        for par in (0, 1):
            idx = np.arange(s + par, min(s + BLOCK, n), 2)
            perm[idx] = rng.permutation(idx)
    return perm


def shuffle(x, rng):
    return x[shuffle_idx(len(x), rng)]


def run_case(xs, xd, per, what):
    """what: size — размеры (исходная проверка); dur — длительности теми же прогнозами;
    jsize / jdur — эталоны и аналоги по форме «размер + длительность» для размера / длительности."""
    if what == 'size':
        x = xs
    elif what == 'dur':
        x = xd
    else:
        x = xs if what == 'jsize' else xd
    I, P, sim = predictions(x)
    if what in ('jsize', 'jdur'):
        P = {k: P[k] for k in ('N1', 'N2', 'N3')}
        sim = {}
        PJ, SJ = joint_analogs(xs, xd, 'size' if what == 'jsize' else 'dur')
        P.update(PJ)
        sim.update(SJ)
    return pd.DataFrame(evaluate(x, per, I, P, sim))


def main(what='size'):
    os.makedirs(OUT, exist_ok=True)
    d = load()
    allrows = []
    for tf in TFS:
        for th in THS:
            xs, xd, per = legs_of(d, tf, th)
            x = xs
            real = run_case(xs, xd, per, what)
            rng = np.random.default_rng(tf * 10 + int(th * 10))
            sh = []
            for _ in range(NSHUF):
                pm = shuffle_idx(len(xs), rng)      # размер и длительность хода переставляются вместе
                sh.append(run_case(xs[pm], xd[pm], per, what))
            S = pd.concat(sh)
            g = S.groupby(['period', 'pred'])
            q = g[['skill', 'brk_acc']].quantile(0.95).rename(columns={'skill': 'skill_sh95', 'brk_acc': 'brk_sh95'})
            mu = g[['skill', 'brk_acc']].mean().rename(columns={'skill': 'skill_sh', 'brk_acc': 'brk_sh'})
            real = real.merge(q, on=['period', 'pred']).merge(mu, on=['period', 'pred'])
            real.insert(0, 'tf', f'M{tf}' if tf < 60 else 'H1')
            real.insert(1, 'zz', th)
            real['legs'] = len(x)
            real['dur_median'] = float(np.median(np.exp(xd)))
            allrows.append(real)
            print(f'TF {tf} ZZ {th}: отрезков {len(x)}', flush=True)
    R = pd.concat(allrows)
    name = 'spiral_legs.csv' if what == 'size' else f'spiral_{what}.csv'
    R.to_csv(os.path.join(OUT, name), index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 500)
    print(R.round(3).to_string(index=False))


def selftest():
    # идеальная спираль: размер умножается на 0.8 каждый шаг -> SA и F-прогнозы точны
    x = np.log(100 * 0.8 ** np.arange(400) + 1e-9)
    I, P, _ = predictions(x)
    assert np.allclose(P['SA'], x[I + 1]) and np.allclose(P['F3'], x[I + 1])
    # период 3 с масштабом: фигура повторяется -> F3 точен, N1 нет
    base = np.log(np.array([10., 4., 7.]))
    x = np.r_[[base[j % 3] + 0.01 * (j // 3) for j in range(400)]]
    I, P, _ = predictions(x)
    assert np.allclose(P['F3'], x[I + 1]) and not np.allclose(P['N1'], x[I + 1])
    assert np.allclose(P['A3'], x[I + 1], atol=0.02)
    # совместная форма: размеры и длительности повторяются с периодом 3 -> J3 точен по обеим осям
    xd = np.r_[[np.log([5., 2., 9.])[j % 3] for j in range(400)]]
    for tgt, y in (('size', x), ('dur', xd)):
        PJ, _ = joint_analogs(x, xd, tgt)
        assert np.allclose(PJ['J3'], y[I + 1], atol=0.02), tgt
    print('selftest OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        w = 'size'
        for a in sys.argv[1:]:
            if a.startswith('--what='):
                w = a.split('=', 1)[1]
        assert w in ('size', 'dur', 'jsize', 'jdur')
        main(w)
