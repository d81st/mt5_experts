"""Три связки на новых рынках, H1, выход F. docs/prereg/2026-12-31-bricks-new-markets.md. python3 new_markets.py --dir ПАПКА"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze import SETS, combo, p1, tstat  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
A = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{a.dir}/*_60.pkl"))], ignore_index=True); A["y"] = A.time.dt.year; A["mo"] = A.y * 12 + A.time.dt.month; S = sorted(A.sym.unique()); print("рынки", S, "мест", len(A))
for k in (0, 12, 13, 15):
    q = A[(combo(k, A) if k else np.ones(len(A), bool)) & A.RF.notna()]; m, _, n = tstat(q.RF, q.mo); d, t, _ = tstat(q.RF - q.CF, q.mo); y = q.groupby("y").RF.sum(); s = q.groupby("sym").RF.mean()
    print(f"{k:2d} {SETS.get(k, 'все места (для сравнения)'):28s} n={n} R {m:+.3f} (2017–22 {q.RF[q.y < 2023].mean():+.3f}, 2023–26 {q.RF[q.y >= 2023].mean():+.3f}), над контролем {d:+.3f} t {t:+.2f} p {p1(t):.4f} (порог 0.0167) | лет в плюсе {(y > 0).sum()} из {len(y)} | рынков в плюсе {(s > 0).sum()} из {len(s)}: " + " ".join(f"{i}:{v:+.2f}" for i, v in s.items()))
