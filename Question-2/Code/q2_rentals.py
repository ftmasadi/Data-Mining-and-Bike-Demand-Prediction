"""
Data Mining Project 07 - Question 2: Predicting daily rentals (rides)
Run from the repository root or any working directory: python Question-2/Code/q2_rentals.py
Method (course slides): linear / polynomial regression solved by the normal
equation, z-score scaling, K-fold cross-validation, repeated sampling.
"""
import pandas as pd, numpy as np
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d=pd.read_csv(ROOT / "data" / "raw" / "Bikes_07.csv")
F=['temp','rain','wind','classes','people','bikes']
tr,va,te=[d[d['set']==s].reset_index(drop=True) for s in('train','valid','test')]
def fit(train,deg,feats=F):
    """deg: int or dict{feature:degree}. All statistics come from `train` only."""
    deg=deg if isinstance(deg,dict) else {f:deg for f in feats}
    fill=train[F].median(); fill['temp']=train.temp.mean()
    Z=train[F].fillna(fill); m,s=Z.mean(),Z.std(ddof=0)
    def raw(df):
        z=(df[F].fillna(fill)-m)/s
        return np.column_stack([z[f].values**p for f,k in deg.items() for p in range(1,k+1)])
    A=raw(train); am,as_=A.mean(0),A.std(0)
    X=lambda df: np.column_stack([np.ones(len(df)),(raw(df)-am)/as_])
    Xt=X(train)
    th=np.linalg.solve(Xt.T@Xt, Xt.T@train.rides.values)   # theta=(X'X)^-1 X'y
    names=[f+('' if p==1 else f'^{p}') for f,k in deg.items() for p in range(1,k+1)]
    pred=lambda df:X(df)@th
    pred.theta=dict(zip(['intercept']+names,th));pred.fill=fill;pred.m=m;pred.s=s;pred.am=am;pred.as_=as_
    return pred
mse=lambda y,p:float(np.mean((y-p)**2)); rmse=lambda y,p:mse(y,p)**.5; mae=lambda y,p:float(np.mean(abs(y-p)))
def cv(deg,feats=F,k=10,reps=10):
    res=[]
    for r in range(reps):
        idx=np.random.default_rng(r).permutation(len(tr))
        for i,fold in enumerate(np.array_split(idx,k)):
            a=tr.drop(fold);b=tr.iloc[fold];p=fit(a,deg,feats)
            res.append((r,i,rmse(a.rides,p(a)),rmse(b.rides,p(b))))
    return pd.DataFrame(res,columns=['rep','fold','train','held'])
FINAL={f:1 for f in F}|{'bikes':2}          # six inputs + bikes^2
lin,fin,p8=fit(tr,1),fit(tr,FINAL),fit(tr,8)

# ---- 1. degree comparison: 10-fold CV repeated 10 times (train), then validation
rows=[]
for k in range(1,9):
    c=cv(k); p=fit(tr,k)
    rows.append((k,c.train.mean(),c.held.mean(),c.held.std(),rmse(tr.rides,p(tr)),rmse(va.rides,p(va))))
T=pd.DataFrame(rows,columns=['degree','cv_train','cv_held','cv_sd','train','valid'])
print(T.round(3).to_string(index=False))
alts={'bikes^2 only':FINAL}
alts|={'deg2 without '+f:{g:2 for g in F if g!=f} for f in F}
for n,a in alts.items():
    print(n, round(cv(a).held.mean(),3), round(rmse(va.rides,fit(tr,a)(va)),3))
cl,cf=cv(1),cv(FINAL)
print('folds (repeat 0)\n',pd.DataFrame({'linear':cl[cl.rep==0].held.values,'final':cf[cf.rep==0].held.values}).round(2))
print('final better in',(cf.held<cl.held).sum(),'of',len(cf))

# ---- 2. middle and two ends of demand (cut points from TRAINING rides)
q10,q90=tr.rides.quantile([.1,.9])
def report(masks):
    for n,mk in masks.items():
        v=va[mk]
        for mn,p in [('linear',lin),('final',fin)]:
            e=v.rides.values-p(v)
            print(n,mn,'n=%d bias=%.2f rmse=%.2f mae=%.2f'%(len(v),e.mean(),(e**2).mean()**.5,abs(e).mean()))
report({'low':va.rides<=q10,'middle':(va.rides>q10)&(va.rides<q90),'high':va.rides>=q90})
report({'bikes<=10':va.bikes<=10,'bikes 11-30':va.bikes.between(11,30),'bikes>=31':va.bikes>=31})

# ---- 3. repeated sampling (200 bootstrap samples of train)
rng=np.random.default_rng(0); S=[rng.integers(0,len(tr),len(tr)) for _ in range(200)]
for n,k in [('linear',1),('final',FINAL),('degree 2',2),('degree 8',8)]:
    P,a_,b_=[],[],[]
    for i in S:
        a=tr.iloc[i]; p=fit(a,k); P.append(p(va)); a_.append(rmse(a.rides,p(a))); b_.append(rmse(va.rides,p(va)))
    P=np.array(P)
    print(n,'train %.2f valid %.2f (sd %.2f) bias2+noise %.1f variance %.2f'%(np.mean(a_),np.mean(b_),np.std(b_),mse(va.rides,P.mean(0)),P.var(0).mean()))

# ---- 4. final results (test is used once, after the model is fixed)
for s,df in [('train',tr),('valid',va),('test',te)]:
    for n,p in [('linear',lin),('final',fin)]:
        if s=='test' and n=='linear': continue
        print(s,n,'rmse=%.2f mae=%.2f'%(rmse(df.rides,p(df)),mae(df.rides,p(df))))
print({k:round(float(v),3) for k,v in fin.theta.items()})
print('D4835 linear/final:',lin(d[d.day=='D4835']),fin(d[d.day=='D4835']))

# ---- 5. figures
OUT = ROOT / "Question-2" / "Figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,1,figsize=(6.6,6.2),sharex=True,sharey=True)
for a,p,t in zip(ax,[lin,fin],['Linear (degree 1)','Final model (with bikes$^2$)']):
    e=va.rides-p(va); a.scatter(va.bikes,e,s=9,color='#9aa5b1',label='validation day')
    g=e.groupby(pd.cut(va.bikes,[4,8,12,16,20,24,28,32,36]),observed=True).mean()
    a.plot([i.mid for i in g.index],g.values,'o-',color='#c0392b',lw=2,label='mean error in 4-bike bins')
    a.axhline(0,color='k',lw=.8); a.set_title(t); a.set_ylabel('actual - predicted (rides)')
ax[0].legend(fontsize=8); ax[1].set_xlabel('bikes at 8 a.m.'); plt.tight_layout(); plt.savefig(OUT / 'q2_fig1.png',dpi=200); plt.close()
plt.figure(figsize=(6.6,3.6))
for c,l,m in [('cv_train','CV: training folds','o--'),('cv_held','CV: held-out folds','s-'),('valid','validation set','^-')]:
    plt.plot(T.degree,T[c],m,label=l)
plt.xlabel('polynomial degree'); plt.ylabel('RMSE (rides)'); plt.legend(); plt.tight_layout(); plt.savefig(OUT / 'q2_fig2.png',dpi=200); plt.close()
masks=[va.rides<=q10,(va.rides>q10)&(va.rides<q90),va.rides>=q90]
fig,ax=plt.subplots(1,2,figsize=(6.6,3.2))
for a,fn,t in zip(ax,[lambda e:e.mean(),lambda e:(e**2).mean()**.5],['mean error (bias)','RMSE']):
    for off,p,l in [(-.2,lin,'linear'),(.2,fin,'final')]:
        a.bar(np.arange(3)+off,[fn(va[m].rides-p(va[m])) for m in masks],.4,label=l)
    a.set_xticks(range(3),['low\nn=%d'%masks[0].sum(),'middle\nn=%d'%masks[1].sum(),'high\nn=%d'%masks[2].sum()]); a.set_title(t); a.axhline(0,color='k',lw=.8)
ax[0].set_ylabel('rides (validation)'); ax[1].legend(); plt.tight_layout(); plt.savefig(OUT / 'q2_fig3.png',dpi=200); plt.close()

# ---- 6. uncertainty of the improvement (resample validation days 5000 times)
g=np.random.default_rng(1)
for n,m in [('low',va.rides<=q10),('high',va.rides>=q90),('all',va.rides>0)]:
    v=va[m]; a=(v.rides.values-lin(v))**2; b=(v.rides.values-fin(v))**2
    gain=[a[i].mean()**.5-b[i].mean()**.5 for i in g.integers(0,len(v),(5000,len(v)))]
    print('RMSE gain 95% interval',n,np.percentile(gain,[2.5,97.5]).round(1))
