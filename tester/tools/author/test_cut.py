"""Проверка на заглядывание: признаки и цены сетапов не меняются, если обрезать данные сразу после свечи касания. python3 test_cut.py --data ПАПКА"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import bricks_scan as B
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args(); bad = 0; n = 0; rng = np.random.default_rng(5)
KEY = ["e", "X", "hi", "mss", "lev", "kind", "sd", "T"] + [b for b in B.BR if b not in ("quick",)]
for sym, tf in (("XAUUSD", 60), ("EURUSD", 15), ("GBPUSD", 5)):
    m = pd.read_pickle(f"{a.data}/{sym}.pkl").loc["2023-01":"2023-12"]; pr = {"EURUSD": "GBPUSD", "GBPUSD": "EURUSD"}.get(sym); p = pd.read_pickle(f"{a.data}/{pr}.pkl").loc["2023-01":"2023-12"] if pr else None
    F, _ = B.features(m, tf, sym, p); F = F[F.time > "2023-04-01"]
    for i in rng.choice(len(F), 40, replace=False):
        r = F.iloc[i]
        # данные до начала свечи касания + одна минута, уходящая далеко вниз/вверх: касание остаётся, будущее другое
        cut = m[m.index < r.time]; fake = pd.DataFrame(dict(open=[r.e], high=[max(r.e, r.X, r.hi)], low=[min(r.e, r.X, r.hi)], close=[r.X]), index=[r.time]); q = pd.concat([cut, fake])
        G, _ = B.features(q, tf, sym, p[p.index < r.time] if p is not None else None); g = G[(G.side == r.side) & (G.t_x == r.t_x) & (G.time == r.time)]; n += 1
        if len(g) != 1: bad += 1; print("нет сетапа", sym, tf, r.time, r.side); continue
        for k in KEY:
            u, v = r[k], g.iloc[0][k]
            if not (u == v or (isinstance(u, float) and (np.isclose(u, v) or (np.isnan(u) and np.isnan(v))))): bad += 1; print("отличие", sym, tf, r.time, k, u, v)
print("проверено", n, "расхождений", bad)
