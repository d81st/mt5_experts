"""Независимый пересчёт выхода из вчерашней зоны объёма с разбивкой по форме дня (P, D, b): копия check_value_area.py плюс место POC. python3 check_shape.py ic.pkl"""
import sys

import numpy as np
import pandas as pd

m=pd.read_pickle(sys.argv[1]); assert m.index.max()<pd.Timestamp('2026-10-16')
ny=m.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)
day=(ny+pd.Timedelta(hours=6)).normalize()          # 18:00 NY -> next date
m=m.assign(day=day)
h=m.resample('60min').agg(o=('open','first'),h=('high','max'),l=('low','min'),c=('close','last')).dropna()
tr=np.maximum(h.h-h.l,np.maximum((h.h-h.c.shift()).abs(),(h.l-h.c.shift()).abs()))
O,H,L,C=(m[x].to_numpy() for x in('open','high','low','close')); T=m.index; tv=m.tv.to_numpy(float)
for name,atr in(('Уайлдер',tr.ewm(alpha=1/14,adjust=False).mean()),('простой',tr.rolling(14).mean())):
    g=m.groupby('day').indices; ds=sorted(g); R=[];free=pd.Timestamp('2000')
    for p,q in zip(ds,ds[1:]):
        a,b=g[p],g[q]
        if len(a)<1000 or (q-p).days>4 or T[b[0]]<pd.Timestamp('2017-04-03'): continue
        A=atr[:T[b[0]].floor('h')-pd.Timedelta(hours=1)]
        if not len(A): continue
        A=A.iloc[-1]; st=.1*A; cnt={}
        lo=np.floor(L[a]/st).astype(int);hi=np.floor(H[a]/st).astype(int)
        base=lo.min(); v=np.zeros(hi.max()-base+1)
        for x,y,t in zip(lo,hi,tv[a]): v[x-base:y-base+1]+=t/(y-x+1)
        i=j=int(v.argmax()); i0_=i; s=v[i]
        while s<.7*v.sum():
            d=v[i-1] if i else -1; u=v[j+1] if j+1<len(v) else -1
            if u>=d: j+=1;s+=u
            else: i-=1;s+=d
        dn,up=(i+base)*st,(j+base+1)*st
        r_=((i0_+base+.5)*st-L[a].min())/(H[a].max()-L[a].min()); sh=1 if r_>=2/3 else -1 if r_<=1/3 else 0
        if not dn<=O[b[0]]<=up: continue
        hh=pd.Series(C[b],T[b]).resample('60min').last().dropna()
        sig=hh[(hh>up)|(hh<dn)]
        if not len(sig): continue
        te=sig.index[0]+pd.Timedelta(hours=1); side=1 if sig.iloc[0]>up else -1
        k=T.searchsorted(te)
        if k>=len(T) or T[k]-te>pd.Timedelta(minutes=5) or te<free: continue
        a1=atr[:te-pd.Timedelta(hours=1)].iloc[-1]; e=O[k]; n=T.searchsorted(te+pd.Timedelta(hours=24)); out=None
        if n>=len(T): continue
        for z in range(k,n):
            dist=a1 if z-k<360 else 3*a1; lev=e-side*dist
            if side==1 and L[z]<=lev: out=min(O[z],lev);break
            if side==-1 and H[z]+.17>=lev: out=max(O[z]+.17,lev);break
        cost=0
        if out is None: z=n-1; out=C[z]+(0 if side==1 else .17)
        if side==1: cost=.17
        R.append((te,side,(side*(out-e)-cost)/(3*a1),sh)); free=T[z]
    r=pd.DataFrame(R,columns=['te','d','R','sh'])
    for nm,q in (('все',r),('D',r[r.sh==0]),('P/b по форме',r[(r.sh!=0)&(r.sh==r.d)]),('P/b против',r[(r.sh!=0)&(r.sh!=r.d)])):
        eq=q.R.cumsum(); print(name,nm,len(q),round(q.R.mean(),3),round(eq.iloc[-1],1),'DD',round((eq.cummax().clip(lower=0)-eq).max(),1),q.groupby(q.te.dt.year).R.sum().round(0).tolist())
