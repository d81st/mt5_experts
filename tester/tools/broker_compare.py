"""Сравнение истории золота двух брокеров (Exness XAUUSDm и второй брокер, IC Markets XAUUSD) и прогон
двух кандидатов (Alchemist H1 long x24, пробой Азии 5R) на обеих историях. Только до 2026-10-15
(холдаут с 2026-10-16 не читается: CUT из param_sweep.py).

Время сервера второго брокера находится по данным: для каждой недели — сдвиг k часов, при котором
закрытия H1 совпадают с Exness (UTC+0) лучше всего. Затем проверяется правило «UTC+2 зимой, UTC+3 при летнем
времени США» (сервер, у которого 00:00 = 17:00 Нью-Йорка), и бары переводятся в UTC по нему.

    python3 tester/tools/broker_compare.py --ex-h1 bars_XAUUSDm_H1.csv --ex-m1 bars_XAUUSDm_M1.csv \
        --b2-h1 bars_XAUUSD_H1.csv --b2-m1 bars_XAUUSD_M1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import param_sweep as P  # noqa: E402
import screen as S  # noqa: E402

CUT = P.CUT
COMM = 0.07   # комиссия счёта Raw IC Markets ≈ 7 USD за лот туда-обратно = 0.07 USD на унцию (если счёт Standard — 0)


def load(path):
    """CSV bar-dump: в заголовке 8 имён (последнее — point=…), в строках 7 значений; spread — в пунктах."""
    with open(path) as f:
        point = float(f.readline().strip().split(",")[-1].split("=")[1])
    d = pd.read_csv(path, skiprows=1, header=None, usecols=range(7),
                    names=["time", "open", "high", "low", "close", "tick_volume", "spread_pts"])
    d["time"] = pd.to_datetime(d["time"], format="%Y.%m.%d %H:%M")
    d = d.set_index("time")
    d["spread"] = d["spread_pts"] * point
    d = d[["open", "high", "low", "close", "spread"]]
    d = d[d.index < CUT + pd.Timedelta("1D")]        # запас на сдвиг времени, после перевода режем по CUT
    return d[~d.index.duplicated()].sort_index()


def rule_offset(idx_server):
    """Сдвиг сервера от UTC, ч: 7 + смещение Нью-Йорка (−5 → 2, −4 → 3), по времени сервера (≈UTC)."""
    ny = pd.DatetimeIndex(idx_server).tz_localize("UTC").tz_convert("America/New_York")
    return 7 + np.array([o.total_seconds() / 3600 for o in ny.map(lambda x: x.utcoffset())])


def to_utc(df, offs):
    out = df.copy()
    out.index = df.index - pd.to_timedelta(offs, unit="h")
    out = out[out.index < CUT]
    return out[~out.index.duplicated()].sort_index()


def ic_offset(d, exh, h):
    """Сдвиг сервера IC от UTC — только правило Нью-Йорк + 7. Недели, где история Exness стоит иначе, печатаются.

    До 2026-12-29 недельное расхождение прибавлялось к сдвигу, но весной 2017 (27.02 — 07.05) сдвинута сама история Exness:
    NFP у IC все месяцы стоит на своём месте, 15:30 по серверу. tester/results/quiet-bot.md."""
    w = weekly_offsets(exh[(exh.index >= h.index[0] - pd.Timedelta("7D")) & (exh.index <= h.index[-1] + pd.Timedelta("7D"))], h)
    print("недели, где Exness сдвинут относительно IC, ч:", {str(a): int(k - r) for a, k, r in zip(w["week"], w["k"], w["rule"]) if k != r})
    return rule_offset(d.index)


def weekly_offsets(ex, b2, ks=range(-2, 6)):
    """Для каждой недели — сдвиг k (сервер = UTC + k), минимизирующий медиану |close_b2 − close_ex| по H1."""
    exc = ex["close"]
    rows = []
    for wk, g in b2.groupby(b2.index.to_period("W")):
        if len(g) < 40:
            continue
        best = None
        for k in ks:
            s = pd.Series(g["close"].to_numpy(), index=g.index - pd.Timedelta(hours=k))
            j = pd.concat([s, exc], axis=1, join="inner").dropna()
            if len(j) < 30:
                continue
            m = float(np.median(np.abs(j.iloc[:, 0] - j.iloc[:, 1])))
            if best is None or m < best[1]:
                best = (k, m, len(j))
        if best:
            rows.append(dict(week=wk, k=best[0], med=best[1], n=best[2],
                             rule=int(rule_offset([g.index[len(g) // 2]])[0])))
    return pd.DataFrame(rows)


def price_compare(ex, b2u):
    j = ex[["close", "spread"]].join(b2u[["close", "spread"]], how="inner", lsuffix="_ex", rsuffix="_b2")
    j["diff"] = j["close_b2"] - j["close_ex"]
    out = []
    for y, g in j.groupby(j.index.year):
        out.append(dict(year=y, bars=len(g), diff_mean=g["diff"].mean(), diff_med=g["diff"].median(),
                        absdiff_med=g["diff"].abs().median(), absdiff_p95=g["diff"].abs().quantile(0.95),
                        sp_ex=g["spread_ex"].median(), sp_b2=g["spread_b2"].median(),
                        sp_ex_mean=g["spread_ex"].mean(), sp_b2_mean=g["spread_b2"].mean()))
    return pd.DataFrame(out), j


def coverage(ex, b2u, lo):
    a = ex[ex.index >= lo].index
    b = b2u[b2u.index >= lo].index
    both = a.intersection(b)
    return dict(ex=len(a), b2=len(b), both=len(both), only_ex=len(a.difference(b)), only_b2=len(b.difference(a)))


def spread_by_hour(j):
    return j.groupby(j.index.hour)[["spread_ex", "spread_b2"]].median()


def bot_stats(df, periods):
    st = P.stats(df, periods)
    return st


def overlap(t1, t2, tol="0min"):
    a = pd.DatetimeIndex(t1["t"]).floor("h") if tol == "h" else pd.DatetimeIndex(t1["t"])
    b = pd.DatetimeIndex(t2["t"]).floor("h") if tol == "h" else pd.DatetimeIndex(t2["t"])
    ka = set(zip(a, t1["d"]))
    kb = set(zip(b, t2["d"]))
    return len(ka & kb), len(ka), len(kb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ex-h1", required=True)
    ap.add_argument("--ex-m1", required=True)
    ap.add_argument("--b2-h1", required=True)
    ap.add_argument("--b2-m1", required=True)
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    exh, exm = load(args.ex_h1), load(args.ex_m1)
    exh, exm = exh[exh.index < CUT], exm[exm.index < CUT]
    b2h, b2m = load(args.b2_h1), load(args.b2_m1)
    print(f"Exness H1 {exh.index[0]} … {exh.index[-1]} ({len(exh)}), M1 {exm.index[0]} … {exm.index[-1]} ({len(exm)})")
    print(f"B2     H1 {b2h.index[0]} … {b2h.index[-1]} ({len(b2h)}), M1 {b2m.index[0]} … {b2m.index[-1]} ({len(b2m)})")

    # 1. время сервера
    w = weekly_offsets(exh[exh.index >= b2h.index[0] - pd.Timedelta("7D")], b2h)
    agree = (w["k"] == w["rule"]).mean()
    print(f"\n## Сдвиг сервера по неделям: недель {len(w)}, совпадает с правилом UTC+2/+3 (летнее время США): {agree:.1%}")
    print(w.groupby(w["week"].dt.year)["k"].value_counts().unstack(fill_value=0))
    bad = w[w["k"] != w["rule"]]
    if len(bad):
        print("Недели не по правилу (первые 20):")
        print(bad.head(20).to_string(index=False))
    # Сдвиг = правило (точно ловит переходы на летнее время США) + поправка недели, если неделя по данным
    # стабильно не по правилу (ранний период сервера с другим поясом).
    delta = pd.Series((w["k"] - w["rule"]).to_numpy(), index=w["week"])
    eras = w.assign(delta=w["k"] - w["rule"])
    eras = eras[eras["delta"] != eras["delta"].shift()]
    print("Смены поправки к правилу (неделя → поправка, ч):")
    print(eras[["week", "k", "rule", "delta", "med"]].to_string(index=False))

    def offs(idx):
        wk = pd.DatetimeIndex(idx).to_period("W")
        dl = delta.reindex(wk).fillna(0).to_numpy()
        return rule_offset(idx) + dl

    b2hu = to_utc(b2h, offs(b2h.index))
    b2mu = to_utc(b2m, offs(b2m.index))

    # 2. цены и спред
    for name, ex, b2u, lo in [("H1", exh, b2hu, b2hu.index[0]), ("M1", exm, b2mu, b2mu.index[0])]:
        pc, j = price_compare(ex, b2u)
        print(f"\n## Цены {name} (b2 − Exness, USD; спред — поле spread баров, USD)")
        print(pc.round(3).to_string(index=False))
        print("Покрытие баров:", coverage(ex, b2u, lo))
        if name == "M1":
            print("\nМедианный спред по часам UTC (M1):")
            print(spread_by_hour(j).round(3).T.to_string())
            r1 = j["close_ex"].diff()
            r2 = j["close_b2"].diff()
            ok = (j.index.to_series().diff() == pd.Timedelta("1min")).to_numpy()
            print(f"Корреляция минутных изменений: {np.corrcoef(r1[ok], r2[ok])[0, 1]:.4f}")
            sp_b2 = float(j["spread_b2"].median())
            sp_ex = float(j["spread_ex"].median())

    # 3. боты
    print("\n## Боты (движок param_sweep.py; спред Exness в движке 0.25 USD)")
    rows = []
    A_ex = P.AData(exh[["open", "high", "low", "close"]])
    A_b2 = P.AData(b2hu[["open", "high", "low", "close"]])
    A_raw = P.AData(b2h[b2h.index < CUT][["open", "high", "low", "close"]])
    lo_a = max(pd.Timestamp("2017-01-01"), b2hu.index[0] + pd.Timedelta("400D"))
    per_a = [p for p in P.A_PERIODS if pd.Timestamp(p[2]) > lo_a]
    trades = {}
    for lab, A, sp in [("A Exness", A_ex, None), ("A b2 UTC, спред 0.25", A_b2, None),
                       ("A b2 UTC, спред b2", A_b2, sp_b2), ("A b2 UTC, спред b2 + комиссия", A_b2, sp_b2 + COMM),
                       ("A b2 без перевода времени", A_raw, None)]:
        df = P.a_trades(A, dict(P.A_BASE), sp)
        df = df[pd.DatetimeIndex(df["t"]) >= lo_a]
        trades[lab] = df
        rows.append(dict(bot=lab, **{k: v for k, v in bot_stats(df, per_a).items()}))
    B_ex = P.BData(exm[exm.index >= "2024-01-01"][["open", "high", "low", "close"]])
    B_b2 = P.BData(b2mu[b2mu.index >= "2024-01-01"][["open", "high", "low", "close"]])
    B_raw = P.BData(b2m[(b2m.index >= "2024-01-01") & (b2m.index < CUT)][["open", "high", "low", "close"]])
    per_b = [p for p in P.B_PERIODS if p[0] != "2023"]
    for lab, B, sp in [("B Exness", B_ex, None), ("B b2 UTC, спред 0.25", B_b2, None),
                       ("B b2 UTC, спред b2", B_b2, sp_b2), ("B b2 UTC, спред b2 + комиссия", B_b2, sp_b2 + COMM),
                       ("B b2 без перевода времени", B_raw, None)]:
        df = P.b_trades(B, dict(P.B_BASE), sp)
        trades[lab] = df
        rows.append(dict(bot=lab, **{k: v for k, v in bot_stats(df, per_b).items()}))
    res = pd.DataFrame(rows)
    print(f"A: с {lo_a.date()} (прогрев индикаторов b2), B: с 2024-01-01; спред b2 (медиана M1) {sp_b2:.3f}, Exness {sp_ex:.3f}")
    print(res.round(3).to_string(index=False))
    for a, b, tol in [("A Exness", "A b2 UTC, спред 0.25", "h"), ("B Exness", "B b2 UTC, спред 0.25", "0min")]:
        both, na, nb = overlap(trades[a], trades[b], tol)
        print(f"Совпадение сделок {a} / {b}: {both} общих из {na} и {nb}")


if __name__ == "__main__":
    main()
