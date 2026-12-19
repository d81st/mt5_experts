"""Перебор выхода и фильтра D1 для двух некандидатов, у которых есть сверенный вход в constructor.py:
hybrid-fvg-limit (fvg-H1) и hybrid-trend-channel (chan-H4, chan-D1). Предрегистрация —
docs/prereg/2026-12-19-param-sweep.md, часть C. Движок, случайные входы, поправка на перебор и критерий
прохождения — те же, что в constructor.py (`passed`); меняются только списки выходов и фильтров.

    python3 tester/tools/param_sweep_tier2.py --bars bars_XAUUSDm_M1.csv search --out tier2.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import constructor as C  # noqa: E402

C.ENTRIES = ["fvg-H1", "chan-H4", "chan-D1"]
C.D1F = ["off", "struct", "ema"]
C.SESS = {"all": (0, 24)}
C.REG = ["off"]
C.NEWS = ["off"]
C.EXITS = ["tp2", "tp3", "tp5", "tp7", "tp10", "part2-6be", "time12h", "time24h", "time48h",
           "trail1-1", "trail2-1.5"]

if __name__ == "__main__":
    if "--entries" not in sys.argv and "search" in sys.argv:
        sys.argv += ["--entries", ",".join(C.ENTRIES)]
    C.main()
