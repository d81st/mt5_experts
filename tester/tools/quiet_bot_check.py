"""Сверка бота hybrid-quiet-breakout с расчётом C7: сигналы и сделки одна в одну. tester/results/quiet-bot.md.

    python3 tester/tools/quiet_bot_check.py --m1 bars_XAUUSDm_M1.csv --runs папка [--cost 0.25]

папка — выгруженные из ветки tester-results run-*: отчёты quiet-*_c7.htm / quiet-*_stop3.htm и data/quiet_signals_*.zip.
R бота = прибыль на унцию / обычный стоп (3 ATR сигнального бара, не меньше 1 USD), своп включён.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import hidden_liq as HL  # noqa: E402
import quiet_c7 as Q  # noqa: E402
import three_locks as T  # noqa: E402
from trades import CONTRACT, load_trades  # noqa: E402


def dd(r):
    e = np.r_[0, np.cumsum(r)]; return (np.maximum.accumulate(e) - e).max()


def utc(x):
    """Время сервера Нью-Йорк + 7 ч → UTC."""
    return (pd.DatetimeIndex(x) - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").tz_localize(None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m1", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--cost", type=float, default=.25); ap.add_argument("--nyplus7", action="store_true", help="время в отчётах — Нью-Йорк + 7 ч (IC Markets)"); a = ap.parse_args()
    D = T.Data(Q.read(a.m1)); st = HL.state(D, 60); s = Q.signals(D); te = pd.DatetimeIndex(s[0]); atr = pd.Series(D.X.atr, index=pd.DatetimeIndex(D.X.Ft)); B = st["b"]; allq = []
    for z in sorted(glob.glob(f"{a.runs}/**/quiet_signals_*.zip", recursive=True)):
        g = pd.read_csv(z); g["bar"], g["box"] = (pd.to_datetime(g[x], format="%Y.%m.%d %H:%M") for x in ("bar", "box"))
        if a.nyplus7:
            g["bar"], g["box"] = utc(g.bar), utc(g.box)
        g.index = pd.DatetimeIndex(g.bar) + pd.Timedelta(hours=1); g = g[~g.index.duplicated()]; allq.append(g)
    for tag, x in (("c7", 1.), ("stop3", 0)):
        rows = []
        for p in sorted(glob.glob(f"{a.runs}/**/quiet-*_{tag}.htm", recursive=True), key=os.path.basename):
            t = pd.DataFrame(load_trades(p))
            if len(t) == 0:
                print(os.path.basename(p), "— сделок нет"); continue
            if a.nyplus7:
                t["open_time"], t["close_time"] = utc(t.open_time), utc(t.close_time)
            lo, hi = t.open_time.min().floor("D"), t.open_time.max() + pd.Timedelta(days=1)
            t["te"] = t.open_time.dt.floor("h"); sd = np.maximum(3 * atr.reindex(t.te - pd.Timedelta(hours=1)).to_numpy(), 1.); t["R"] = t.profit / (t.volume * CONTRACT) / sd
            w = (te >= lo) & (te < hi); b, _ = Q.play(D, tuple(v[w] for v in s), a.cost, x); b["te"] = pd.DatetimeIndex(b.signal)
            m = b.merge(t[["te", "dir", "R", "open_time", "close_time", "open_price", "close_price", "exit"]], on="te", how="outer", suffixes=("", "_bot"), indicator=True); same = m[m._merge == "both"]; m["file"] = os.path.basename(p)
            dt = (same.close_time - same.exit).dt.total_seconds() / 60 if "exit_bot" in same else 0
            print(f"{os.path.basename(p):38s} бот {len(t):3d} сд. {t.R.sum():+6.1f}R | расчёт {len(b):3d} сд. {b.R.sum():+6.1f}R | общих {len(same):3d}, сторона та же {(same.d == same.dir).mean():.0%}, выход в пределах 2 мин {(np.abs(dt) <= 2).mean():.0%}, "
                  f"разница R на общих {(same.R_bot - same.R).mean():+.4f} | только бот {(m._merge == 'right_only').sum()}, только расчёт {(m._merge == 'left_only').sum()}"); rows.append(m)
        if rows:
            m = pd.concat(rows, ignore_index=True).sort_values("te", kind="stable"); r, q = m.R_bot.dropna().to_numpy(), m.R.dropna().to_numpy(); u = m[m._merge == "both"]
            print(f"== {tag}: бот {len(r)} сд., {r.sum():+.1f}R, просадка {dd(r):.1f}, PF {r[r > 0].sum() / -r[r < 0].sum():.2f} | расчёт {len(q)} сд., {q.sum():+.1f}R, просадка {dd(q):.1f} | связь R на общих {np.corrcoef(u.R, u.R_bot)[0, 1]:.3f}")
            m.to_csv(f"{a.runs}/check_{tag}.csv", index=False)
    if allq:
        g = pd.concat(allq).sort_index(); lohi = [(q.index.min(), q.index.max()) for q in allq]; w = np.zeros(len(te), bool)
        for lo, hi in lohi:
            w |= (te >= lo) & (te <= hi)
        mine = pd.Series(s[1][w], index=te[w]); c = mine.index.intersection(g.index); print(f"сигналы: бот {len(g)}, расчёт {len(mine)}, общих {len(c)}, сторона та же {(mine[c] == g.dir[c]).mean():.0%}")
        k = B.index.get_indexer(pd.DatetimeIndex(g.box)); z = k >= 0
        for nm, v, col in (("активность", st["E"], "activity"), ("размер", st["R"], "size"), ("верх", pd.Series(st["bh"], index=B.index), "high"), ("низ", pd.Series(st["bl"], index=B.index), "low")):
            e = g[col].to_numpy()[z] - v.to_numpy()[k[z]]; print(f"   {nm}: наибольшая разница {np.nanmax(np.abs(e)):.4f}, медиана {np.nanmedian(np.abs(e)):.5f}")
        print("   только расчёт:", list(mine.index.difference(g.index).strftime("%Y-%m-%d %H"))[:12], "\n   только бот:", list(g.index.difference(mine.index).strftime("%Y-%m-%d %H"))[:12])


if __name__ == "__main__":
    main()
