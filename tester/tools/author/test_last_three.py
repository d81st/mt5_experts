"""Проверка last_three.py: python3 test_last_three.py cut|null ФАЙЛ_МИНУТОК.pkl. cut — на обрезанных данных сделки те же; null — на случайном блуждании вход минус контроль около нуля."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,last_three as M
from concurrent.futures import ProcessPoolExecutor
def fake(ref,z,p0):
    n=len(ref); v=((ref.high-ref.low)/ref.close).rolling(30,min_periods=1).mean().to_numpy()/1.6/np.sqrt(8)
    p=p0*np.exp(np.cumsum((z*v[:,None]).ravel())).reshape(n,8); q=np.c_[np.r_[p0,p[:-1,-1]],p]; return pd.DataFrame(dict(open=q[:,0],high=q.max(1),low=q.min(1),close=q[:,-1]),index=ref.index)
def go(seed):
    r=np.random.default_rng(seed); ref=pd.read_pickle(sys.argv[2]).loc['2018':'2023']; a=r.standard_normal((len(ref),8)); b=.8*a+.6*r.standard_normal(a.shape)
    M.B.COST['XAUUSD']=1e-9; M.B.COST['XAGUSD']=1e-9; M.SWAP=0.; x,h=M.run(fake(ref,a,1500.),'XAUUSD',fake(ref,b,20.)); x['seed']=seed; h['seed']=seed; return x,h
if __name__=='__main__':
    if sys.argv[1]=='cut':
        ref=pd.read_pickle(sys.argv[2]).loc['2019':'2020-06']; r=np.random.default_rng(1); a=r.standard_normal((len(ref),8)); g=fake(ref,a,1500.); s=fake(ref,.8*a+.6*r.standard_normal(a.shape),20.)
        X,_=M.run(g,'XAUUSD',s); bad=tot=0
        for c in r.integers(200000,len(g),4):
            t=g.index[c]; Y,_=M.run(g.iloc[:c],'XAUUSD',s[s.index<t]); lim=t-pd.Timedelta('1h'); kk=['rule','tf','k','f','side']
            u=X[(X.time<lim)&(X.end<c)]; w=Y[(Y.time<lim)]; j=u.merge(w,on=kk,how='left',suffixes=('','_')); m=j.e_.isna()|((j.sd-j.sd_).abs()>1e-9)|((j.rr-j.rr_).abs()>1e-9)|((j.R-j.R_).abs()>1e-9); bad+=m.sum(); tot+=len(j); print(t,len(j),m.sum(),j[m].groupby(['rule','tf']).size().to_dict())
            q=w.merge(X,on=kk,how='left',suffixes=('','_')); print('  лишних в обрезке',q.e_.isna().sum(), q[q.e_.isna()].groupby(['rule','tf']).size().to_dict())
        print('итого',tot,bad)
    else:
        with ProcessPoolExecutor(4) as e: o=list(e.map(go,range(8)))
        x=pd.concat([q[0] for q in o]); h=pd.concat([q[1] for q in o]); x['D']=x.R-x.C; print(x.groupby(['rule','tf','k']).agg(n=('R','size'),R=('R','mean'),D=('D','mean'),se=('D',lambda v:v.std()/len(v)**.5)).round(3))
        h['y']=h.time.dt.year; h['mo']=(h.y*12+h.time.dt.month+h.seed*200)
        for tf,q in h[h.ext.notna()].groupby('tf'): print(tf,M.hazard(q))
