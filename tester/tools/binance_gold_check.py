#!/usr/bin/env python3
"""Качество данных Binance XAUUSDT (фьючерс на золото) против минуток Exness: только сверка, не стратегия.

Свечи 1m из открытого архива data.binance.vision (хранилище S3), в них есть taker_buy_volume — объём, который
купили «по рынку». Дельта = 2 * taker_buy_volume - volume. Месяцы с 2026-10 не берём (холдаут).
Сырые данные в репозиторий не класть.

  python3 tester/tools/binance_gold_check.py --month 2026-03 --m1 bars_XAUUSDm_M1.csv --dir /куда/скачать
"""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

URL = ("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly/klines/"
       "{s}/1m/{s}-1m-{m}.zip")


def load(symbol, month, folder):
    if month >= "2026-10":
        raise SystemExit("холдаут: месяцы с 2026-10 не читаем")
    path = os.path.join(folder, f"{symbol}-1m-{month}.zip")
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        urllib.request.urlretrieve(URL.format(s=symbol, m=month), path)
    b = pd.read_csv(path)
    b.index = pd.to_datetime(b.open_time, unit="ms")
    b["delta"] = 2 * b.taker_buy_volume - b.volume
    return b


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--month", required=True)
    a.add_argument("--m1", required=True)
    a.add_argument("--dir", required=True)
    a.add_argument("--symbol", default="XAUUSDT")
    a = a.parse_args()
    b = load(a.symbol, a.month, a.dir)
    e = pd.read_csv(a.m1, usecols=["time", "open", "close", "tick_volume"])
    e = e[e.time.str.startswith(a.month.replace("-", "."))]
    e.index = pd.to_datetime(e.time, format="%Y.%m.%d %H:%M")
    j = b.join(e, rsuffix="_e", how="inner")
    diff = j.close - j.close_e
    print(f"минут: Binance {len(b)}, Exness {len(e)}, общих {len(j)}")
    print(f"разница цен: медиана {diff.median():.2f}, 5–95 % {diff.quantile(.05):.2f}..{diff.quantile(.95):.2f}")
    rb, re = j.close.diff(), j.close_e.diff()
    print("связь минутных ходов при сдвиге на k минут:", {k: round(float(rb.corr(re.shift(k))), 3) for k in (-1, 0, 1)})
    print(f"оборот в день, медиана: {b.quote_volume.resample('1D').sum().median() / 1e6:.0f} млн USD")
    print(f"связь объёма с тиками Exness (ранг): {j.volume.rank().corr(j.tick_volume.rank()):.2f}")
    for f in ("1min", "5min", "1h"):
        g = j.resample(f).agg({"delta": "sum", "open_e": "first", "close_e": "last"}).dropna()
        r = g.close_e - g.open_e
        against = (np.sign(g.delta) * np.sign(r) < 0).mean()
        print(f"{f}: {len(g)} свечей, связь дельты с ходом той же свечи {g.delta.rank().corr(r.rank()):.2f}, "
              f"дельта против хода {against:.0%}")


if __name__ == "__main__":
    main()
