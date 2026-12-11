"""Наблюдение владельца: «после касания зоны почти всегда есть откат». Доля сделок, где цена до стопа прошла
в нашу сторону +0.5R и +1R, против случайных входов (тот же стоп в USD, тот же час и период).
У лимитки бар исполнения пропускается: его экстремум мог быть до касания. Нужен zonelab_trades.pkl.
Запуск: BARS_M1=... IMBFIBO_WORK=... python3 -I mfe.py [--stage2]  (этап 2 — после zonelab2.py)"""
import sys, os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'imbfibo')); sys.path.insert(0, HERE)
import sim, zonelab as Z
M = Z.load(); pool = sim.make_pool(M)
STAGE2 = '--stage2' in sys.argv
S = pickle.load(open(os.path.join(sim.SP, 'zonelab2_trades.pkl' if STAGE2 else 'zonelab_trades.pkl'), 'rb'))
def mfe_hit(i, dirn, e, d, lv, cap=7200, skip=0):
    i += skip
    j1 = min(i + cap, M.n); lo, hi = M.l[i:j1], M.h[i:j1]
    st = (lo <= e - d) if dirn > 0 else (hi >= e + d)
    s = int(np.argmax(st)) if st.any() else j1 - i
    fav = (hi[:s+1].max() - e) if dirn > 0 else (e - lo[:s+1].min())
    return [fav >= x * d for x in lv]
rng = np.random.default_rng(1); lv = (0.5, 1.0)
KEYS = (['IMB|M15', 'IMB|M60', 'FVG|M60', 'FVG|M15', 'LIQday|M15', 'LIQasia|M15', 'ENG|M1', 'ENG|M15'] if STAGE2 else
        ['FZ|M5|3ATR', 'FZ|M15|3ATR', 'FZ|M30|3ATR', 'FZ|M60|3ATR', 'FD|asia|M5', 'FD|day|M5'])
for key in KEYS:
    for mode in ['LIM', 'NEW1-SF', 'NEW1-SW']:
        tr = [t for t in S[f'{key}|{mode}'] if sim.PERIODS[t[1]][0] in sim.FIT]
        a = np.array([mfe_hit(t[0], t[3], t[4], abs(t[4]-t[5]), lv, skip=1 if mode == 'LIM' else 0) for t in tr])
        b = []
        for t in tr:
            p = pool[(t[1], t[2])]; i = p[rng.integers(len(p))]
            b.append(mfe_hit(i, t[3], M.o[i], abs(t[4]-t[5]), lv))
        b = np.array(b)
        print(f'{key:12s} {mode:8s} n={len(tr):5d}  +0.5R до стопа: {a[:,0].mean():.2f} (случайно {b[:,0].mean():.2f})   +1R: {a[:,1].mean():.2f} (случайно {b[:,1].mean():.2f})')
