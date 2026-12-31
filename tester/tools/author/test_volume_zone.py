"""Проверка volume_zone.py: python3 test_volume_zone.py cut|null ФАЙЛ.pkl. cut — на обрезанных данных сигналы те же, профиль сверен простым счётом; null — на случайном блуждании вход минус контроль около нуля."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, volume_zone as M
from concurrent.futures import ProcessPoolExecutor


def go(seed):
    ref = pd.read_pickle(sys.argv[2]).loc["2018":"2023"]; r = np.random.default_rng(seed); n = len(ref); v = ((ref.high - ref.low) / ref.close).rolling(30, min_periods=1).mean().to_numpy() / 1.6 / np.sqrt(16)
    p = (1500 * np.exp(np.cumsum((r.standard_normal((n, 16)) * v[:, None]).ravel()))).reshape(n, 16); q = np.c_[np.r_[1500., p[:-1, -1]], p]; M.B.COST["XAUUSD"] = 1e-9; import last_three; last_three.SWAP = 0.
    return M.run(pd.DataFrame(dict(open=q[:, 0], high=q.max(1), low=q.min(1), close=q[:, -1], tv=ref.tv.to_numpy()), index=ref.index), "XAUUSD").assign(seed=seed)


if __name__ == "__main__":
    if sys.argv[1] == "cut":
        m = pd.read_pickle(sys.argv[2]).loc["2019":"2021"]; X = M.run(m, "XAUUSD", True)[0]; bad = tot = 0; r = np.random.default_rng(1)
        for c in r.integers(300000, len(m), 6):
            Y = M.run(m.iloc[:c], "XAUUSD", True)[0]; u, w = (z[z.f < c - 5].reset_index(drop=True) for z in (X, Y)); tot += len(u); k = ["rule", "f", "side", "e", "sd", "rr"]; u, w = (z.sort_values(k)[k].reset_index(drop=True) for z in (u, w)); bad += abs(len(u) - len(w)) if len(u) != len(w) else int(((u[k[:3]] != w[k[:3]]).any(axis=1) | (np.abs(u[k[3:]] - w[k[3:]]) > 1e-9).any(axis=1)).sum())
        for _ in range(60):                                   # профиль простым счётом
            a = r.integers(0, len(m) - 1400); z = m.iloc[a:a + 1380]; st = (z.high - z.low).mean() * 3; cnt = {}
            for lo, hi, t in zip(z.low, z.high, z.tv):
                k = range(int(np.floor(lo / st)), int(np.floor(hi / st)) + 1)
                for i in k: cnt[i] = cnt.get(i, 0) + t / len(k)
            v0, p, v1, _, _ = M.profile(z.low.to_numpy(), z.high.to_numpy(), z.tv.to_numpy(), st); s = sum(v for i, v in cnt.items() if v0 - 1e-6 <= (i + .5) * st <= v1 + 1e-6) / sum(cnt.values()); assert np.isclose(cnt[int(np.floor(p / st))], max(cnt.values())) and .7 - 1e-9 <= s < .95, s
        print("сигналов", tot, "расхождений", bad, "; профиль: 60 окон")
    else:
        with ProcessPoolExecutor(4) as e: x = pd.concat(e.map(go, range(12)))
        x["D"] = x.R - x.C; print(x.groupby("rule").agg(n=("R", "size"), R=("R", "mean"), D=("D", "mean"), se=("D", lambda v: v.std() / len(v) ** .5)).round(3))
