"""C7 и C8 вместе, по половине риска: описательно, правила обоих заморожены — docs/prereg/2027-01-01-narrow-hour.md, раздел «Справочно».

    python3 tester/tools/pair_c7_c8.py --m1 минутки.pkl|csv --cost 0.17 --swap 0.49 [--from 2017-04-03]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import balanced_exit_c8 as C8  # noqa: E402
import param_sweep as P  # noqa: E402
import quiet_c7 as Q  # noqa: E402
import three_locks as T  # noqa: E402


def line(name, t, r):
    o = np.argsort(t.to_numpy(), kind="stable"); r = r.to_numpy()[o]; t = pd.DatetimeIndex(t.to_numpy()[o]); eq = np.r_[0, r.cumsum()]; dd = (np.maximum.accumulate(eq) - eq).max(); y = pd.Series(r).groupby(t.year).sum(); m = pd.Series(r, index=t).resample("MS").sum()
    print(f"{name:22s} сделок {len(r):5d}, итог {eq[-1]:+6.1f}, просадка {dd:5.1f}, итог/просадка {eq[-1] / dd:5.2f}, Шарп по месяцам {m.mean() / m.std() * 12 ** .5:+.2f}, лет в плюсе {(y > 0).sum()} из {len(y)} | " + " ".join(f"{k}:{v:+.0f}" for k, v in y.items())); return m


ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--cost", type=float, required=True); ap.add_argument("--swap", type=float, required=True); ap.add_argument("--from", dest="a", default="2017-04-03"); a = ap.parse_args(); P.SWAP = a.swap
D = T.Data(Q.read(a.m1)); lo = np.datetime64(a.a); b = {}
for n, mod in (("C7", Q), ("C8", C8)):
    s = mod.signals(D); w = s[0] >= lo; b[n] = Q.play(D, tuple(v[w] for v in s), a.cost)[0]
m7, m8 = (line(n, b[n].exit, b[n].R) for n in ("C7", "C8")); z = pd.concat([b["C7"], b["C8"]]); line("вместе, по 0.5 риска", z.exit, z.R / 2)
x, y = b["C7"], b["C8"]; n = np.array([next((int(r.d == q.d) * 2 - 1 for q in x[(x.entry <= r.entry) & (x.exit > r.entry)].itertuples()), 0) for r in y.itertuples()])      # только то, что известно на входе C8
print(f"связь по месяцам {pd.concat([m7, m8], axis=1).fillna(0).corr().iloc[0, 1]:+.2f}; на входе C8: " + "; ".join(f"{s} {(n == k).sum()} сд., {y.R[n == k].mean():+.3f} ± {y.R[n == k].std() / (n == k).sum() ** .5:.3f}, итог {y.R[n == k].sum():+.1f}" for k, s in ((1, "C7 уже открыта в ту же сторону"), (-1, "C7 открыта навстречу"), (0, "C7 нет"))))
