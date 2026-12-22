"""Пара кандидатов (Alchemist long x24 и пробой Азии 5R) на 2017 — 2026-10: итог и просадка по отрезкам и годам.
Alchemist — H1 Exness; пробой Азии — минутки IC Markets 2017–2022 (в UTC) и Exness с 2023. Риск 1 % на сделку,
сделки по времени входа. Данные до 2026-10-15.

    python3 tester/tools/pair_history.py --ex-h1 bars_XAUUSDm_H1.csv --ex-m1 bars_XAUUSDm_M1.csv \\
        --b2-h1 b2/bars_XAUUSD_H1.csv --b2-m1-hist b2hist/bars_XAUUSD_M1.csv
"""
import argparse, os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import param_sweep as P, screen as S, broker_compare as BC, trading_day_box as T
ap=argparse.ArgumentParser()
for x in ('--ex-h1','--ex-m1','--b2-h1','--b2-m1-hist'): ap.add_argument(x,required=True)
args=ap.parse_args()
exh=BC.load(args.ex_h1); exh=exh[exh.index<P.CUT]
exm=BC.load(args.ex_m1); exm=exm[exm.index<P.CUT]
assert exm.index[-1]<pd.Timestamp('2026-10-16') and exh.index[-1]<pd.Timestamp('2026-10-16')
b2h=BC.load(args.b2_h1)
w=BC.weekly_offsets(exh[exh.index>=b2h.index[0]-pd.Timedelta('7D')],b2h)
delta=pd.Series((w['k']-w['rule']).to_numpy(),index=w['week'])
hist=BC.load(args.b2_m1_hist)
off=BC.rule_offset(hist.index)+delta.reindex(pd.DatetimeIndex(hist.index).to_period('W')).fillna(0).to_numpy()
histu=BC.to_utc(hist,off)
h1=S.load_m5(args.ex_h1)[['open','high','low','close']]
A=P.a_trades(P.AData(h1),dict(P.A_BASE)); A=A[(A.t>='2017')]
Bh=T.trades(histu,T.STD); Bh=Bh[(Bh.t>='2017')&(Bh.t<'2023')]
Bx=T.trades(exm,T.STD); Bx=Bx[Bx.t>='2023']
B=pd.concat([Bh,Bx])
pair=pd.concat([A.assign(bot='A'),B.assign(bot='B')]).sort_values('t')
def st(df):
    df=df.sort_values('t'); r=df.R.to_numpy(); eq=np.r_[0,np.cumsum(r)]; pk=np.maximum.accumulate(eq)
    j=int(np.argmax(pk-eq)); i=int(np.argmax(eq[:j+1])); c=np.r_[1,np.cumprod(1+.01*r)]
    cdd=(1-c/np.maximum.accumulate(c)).max()
    return f"n={len(r)} R={r.mean():+.3f} итог {eq[-1]:+.1f} проср {(pk-eq).max():.1f} ({df.t.iloc[min(i,len(df)-1)].date()}→{df.t.iloc[j-1].date()}) | сложн.: {100*(c[-1]-1):+.0f}% DD {100*cdd:.1f}%"
for lab,a,b in [('2017–2026','2017','2027'),('2017–2022','2017','2023'),('2023–2026','2023','2027'),('2024–2026','2024','2027')]:
    print('##',lab)
    for n,d in (('Alchemist',A),('Азия',B),('пара',pair)): print(f"  {n:10s}",st(d[(d.t>=a)&(d.t<b)]))
print(pd.DataFrame({'A':A.groupby(A.t.dt.year).R.sum(),'B':B.groupby(B.t.dt.year).R.sum()}).assign(pair=lambda x:x.A+x.B).round(1).T.to_string())
