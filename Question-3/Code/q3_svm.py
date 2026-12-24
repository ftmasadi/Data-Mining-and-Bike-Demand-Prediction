"""
Data Mining Project 07 - Question 3: Predicting the closing level with SVM
Run from the repository root or any working directory: python Question-3/Code/q3_svm.py
Needs: pandas, numpy, matplotlib, scikit-learn
All statistics (fill values, mean, std) come from training rows only.
"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "data" / "raw" / "Bikes_07.csv")
F = ['temp','rain','wind','classes','people','bikes']
C_ = ['Low','Mid','High']
tr, va, te = [d[d['set']==s].reset_index(drop=True) for s in ('train','valid','test')]

def scaler(train):
    """Median fill (mean for temp), then z-score; learned from `train` only."""
    fill = train[F].median(); fill['temp'] = train.temp.mean()
    A = train[F].fillna(fill); m, s = A.mean(), A.std(ddof=0)
    f = lambda df: ((df[F].fillna(fill)-m)/s).values
    f.fill, f.m, f.s = fill, m, s
    return f

class Model:
    """Three binary SVMs combined by one-vs-rest ('ovr') or one-vs-one ('ovo')."""
    def __init__(self, train, params, multi='ovr'):
        self.z, self.multi = scaler(train), multi
        X, y = self.z(train), train.level.values
        self.m = {}
        if multi=='ovr':
            for c in C_: self.m[c] = SVC(**params).fit(X, np.where(y==c,1,-1))
        else:
            for a,b in combinations(C_,2):          # positive score -> a
                k = np.isin(y,[a,b]); self.m[a,b] = SVC(**params).fit(X[k], np.where(y[k]==a,1,-1))
    def scores(self, df):
        return pd.DataFrame({k: m.decision_function(self.z(df)) for k,m in self.m.items()})
    def predict(self, df):
        S = self.scores(df)
        if self.multi=='ovr':                       # largest score wins
            return np.array(C_)[S[C_].values.argmax(1)]
        out = []
        for _,r in S.iterrows():                    # votes; tie -> largest sum of signed scores
            v = dict.fromkeys(C_,0); t = dict.fromkeys(C_,0.0)
            for a,b in combinations(C_,2):
                x = r[(a,b)]; v[a if x>0 else b] += 1; t[a] += x; t[b] -= x
            out.append(max(C_, key=lambda c:(v[c],t[c])))
        return np.array(out)

def metrics(y, p):
    r = {'acc': np.mean(y==p)}
    for c in C_:
        tp = np.sum((y==c)&(p==c)); fp = np.sum((y!=c)&(p==c)); fn = np.sum((y==c)&(p!=c))
        r |= {f'TP_{c}':tp, f'FP_{c}':fp, f'FN_{c}':fn,
              f'P_{c}': tp/(tp+fp) if tp+fp else 0.0, f'R_{c}': tp/(tp+fn),
              f'F1_{c}': 2*tp/(2*tp+fp+fn)}
    r['macroF1'] = np.mean([r[f'F1_{c}'] for c in C_])
    return r
confusion = lambda y,p: pd.crosstab(pd.Categorical(y,C_), pd.Categorical(p,C_), dropna=False).values

folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(tr, tr.level))
def cv(params, multi='ovr', rule=None):
    out = []
    for i,j in folds:
        a, b = tr.iloc[i], tr.iloc[j]; m = Model(a, params, multi)
        p = rule(m,b) if rule else m.predict(b)
        out.append(metrics(b.level.values, p) | {'train_err': np.mean(m.predict(a)!=a.level.values)})
    return pd.DataFrame(out)

LIN  = lambda C:       dict(kernel='linear', C=C)
POLY = lambda C,d=2:   dict(kernel='poly', degree=d, gamma=1/6, coef0=1, C=C)
RBF  = lambda C,g=.05: dict(kernel='rbf', gamma=g, C=C)

# 1. Settings search (CV on training days, then validation)
grid = [('linear',LIN(c),f'C={c}') for c in (.01,.1,1,10)] \
     + [(f'poly d={k}',POLY(c,k),f'C={c}') for k in (2,3) for c in (.1,1,10,100)] \
     + [('RBF g=%.3f'%g,RBF(c,g),f'C={c}') for g in (.05,1/6,.5) for c in (.1,1,10,100)]
G = []
for n,p,l in grid:
    c = cv(p); m = Model(tr,p); v = metrics(va.level.values, m.predict(va))
    G.append(dict(kernel=n, C=p['C'], cv_F1H=c.F1_High.mean(), cv_sd=c.F1_High.std(), cv_err=c.acc.rsub(1).mean(),
                  train_err=np.mean(m.predict(tr)!=tr.level), valid_err=1-v['acc'], valid_F1H=v['F1_High']))
G = pd.DataFrame(G); print(G.round(3).to_string(index=False))

FINALISTS = {'Linear (C=1)':LIN(1), 'Polynomial d=2 (C=1)':POLY(1), 'RBF g=0.05 (C=10)':RBF(10)}
M = {n: Model(tr,p) for n,p in FINALISTS.items()}
P = {n: m.predict(va) for n,m in M.items()}
for n,p in P.items():
    print('\n',n); print(confusion(va.level,p)); print({k:round(float(x),3) for k,x in metrics(va.level.values,p).items()})
CV = {n: cv(p) for n,p in FINALISTS.items()}
for n,c in CV.items():
    print(n,'CV F1H %.3f±%.3f R_H %.3f P_H %.3f acc %.3f train_err %.3f'%(c.F1_High.mean(),c.F1_High.std(),c.R_High.mean(),c.P_High.mean(),c.acc.mean(),c.train_err.mean()))
    print('  by repeat F1H', c.F1_High.values.reshape(5,5).mean(1).round(3))
for a,b in combinations(CV,2):
    x = CV[b].F1_High-CV[a].F1_High; print(b,'minus',a,'%.3f better %d worse %d tie %d'%(x.mean(),(x>0).sum(),(x<0).sum(),(x==0).sum()))
rng = np.random.default_rng(0); idx = rng.integers(0,len(va),(3000,len(va)))
for a,b in combinations(P,2):
    g = [metrics(va.level.values[i],P[b][i])['F1_High']-metrics(va.level.values[i],P[a][i])['F1_High'] for i in idx]
    print('bootstrap F1H',b,'-',a,np.percentile(g,[2.5,97.5]).round(3))

# 2. One vs one against one vs rest (kernel fixed: polynomial d=2, C=1)
ovo = Model(tr,POLY(1),'ovo'); ovr = M['Polynomial d=2 (C=1)']
for n,m in [('OvR',ovr),('OvO',ovo)]:
    p = m.predict(va); c = cv(POLY(1), m.multi)
    print('\n',n,'CV F1H %.3f acc %.3f'%(c.F1_High.mean(),c.acc.mean()),'train_err %.3f'%np.mean(m.predict(tr)!=tr.level))
    print(confusion(va.level,p)); print({k:round(float(x),3) for k,x in metrics(va.level.values,p).items()})
po, pr = ovo.predict(va), ovr.predict(va)
So, Sr = ovo.scores(va), ovr.scores(va)
dis = np.where(po!=pr)[0]; print('disagree:',len(dis))
for i in dis:
    print(va.loc[i,['day',*F,'level']].to_dict(), 'ovr',pr[i],Sr.loc[i].round(3).to_dict(),'ovo',po[i],So.loc[i].round(3).to_dict(),ovr.z(va.iloc[[i]]).round(2))

# 3. Margin and cost of violations (polynomial d=2, three binary OvR problems)
for C in (.01,.1,1,10,100):
    m = Model(tr,POLY(C))
    for c,s in m.m.items():
        X = m.z(tr); y = np.where(tr.level==c,1,-1)
        K = (s.support_vectors_@s.support_vectors_.T/6+1)**2; a = s.dual_coef_[0]
        xi = np.maximum(0,1-y*s.decision_function(X))
        print('C',C,c,'margin %.3f SV %d slack %.1f wrong %d'%(2/np.sqrt(a@K@a),len(s.support_),xi.sum(),(xi>1).sum()))

# 4. Decision rules for sending the van (polynomial d=2, OvR)
def rule_argmax(m,df): return m.predict(df)
def rule_cut(t):
    def f(m,df):
        S = m.scores(df)[['Low','High']]
        return np.where(S.max(axis=1)>t, S.idxmax(axis=1), 'Mid')
    return f
def van(y,p):
    missed = int(np.sum((y!='Mid')&(p!=y))); false = int(np.sum((p!='Mid')&(p!=y)))
    return missed, false
RULES = {'largest score':rule_argmax, 'cutoff 0':rule_cut(0), 'cutoff -0.5':rule_cut(-.5)}
for n,r in RULES.items():
    p = r(ovr,va); v = metrics(va.level.values,p); c = cv(POLY(1),rule=r)
    print(n,'missed,false',van(va.level.values,p),'F1H %.3f R_H %.3f P_H %.3f TP %d FP %d'%(v['F1_High'],v['R_High'],v['P_High'],v['TP_High'],v['FP_High']),
          'F1L %.3f'%v['F1_Low'],'CV F1H %.3f F1L %.3f missed %.1f false %.1f'%(c.F1_High.mean(),c.F1_Low.mean(),(c.FN_High+c.FN_Low).mean(),(c.FP_High+c.FP_Low).mean()))
    print(confusion(va.level,p))

# 5. One difficult validation day traced through the dual form  f(x)=sum(alpha_i y_i K(x_i,x))+b
x = ovr.z(va[va.day=='D1755'])[0]
for label,m in [('ovr',ovr),('ovo',ovo)]:
    for k,s in m.m.items():
        K = (s.support_vectors_@x/6+1)**2; t = s.dual_coef_[0]*K
        print('TRACE',label,k,'SV',len(t),'pos %.3f neg %.3f b %.3f f %.3f'%(t[t>0].sum(),t[t<0].sum(),s.intercept_[0],t.sum()+s.intercept_[0]))
print('z D1755',dict(zip(F,x.round(2))))

# 6. Figures
OUT = ROOT / "Question-3" / "Figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size':9})
col = {'Low':'#2471a3','Mid':'#aab7b8','High':'#c0392b'}
fig,ax = plt.subplots(1,2,figsize=(6.6,3.0))
for a,f in zip(ax,['people','rain']):
    for c in ['Mid','Low','High']:
        s = tr[tr.level==c]; a.scatter(s.bikes,s[f],s=8,c=col[c],label=c,alpha=.8)
    a.set_xlabel('bikes at 8 a.m.')
ax[0].set_ylabel('people (7-8 a.m.)'); ax[1].set_ylabel('rain (mm)'); ax[0].legend(title='actual level')
plt.tight_layout(); plt.savefig(OUT / 'q3_fig1.png',dpi=200); plt.close()
med = tr[F].median()
gx,gy = np.meshgrid(np.linspace(0,36,200), np.linspace(400,2800,200))
g = pd.DataFrame({f: med[f] for f in F}, index=range(gx.size)); g['bikes']=gx.ravel(); g['people']=gy.ravel()
fig,ax = plt.subplots(1,3,figsize=(6.8,2.8),sharey=True)
from matplotlib.colors import ListedColormap
for a,(n,m) in zip(ax,M.items()):
    z = np.array([C_.index(c) for c in m.predict(g)]).reshape(gx.shape)
    a.pcolormesh(gx,gy,z,cmap=ListedColormap([col[c] for c in C_]),vmin=0,vmax=2,alpha=.35,shading='auto')
    for c in C_:
        s = va[va.level==c]; a.scatter(s.bikes,s.people,s=6,c=col[c],label=c)
    a.set_title(n,fontsize=8); a.set_xlabel('bikes at 8 a.m.')
ax[0].set_ylabel('people (7-8 a.m.)'); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT / 'q3_fig2.png',dpi=200); plt.close()
fig,ax = plt.subplots(figsize=(6.0,2.8))
S = ovr.scores(va).High
for i,c in enumerate(C_):
    v = S[va.level==c]; ax.scatter(v, i+rng.uniform(-.2,.2,len(v)), s=9, c=col[c])
for t,l in [(0,'--'),(-.5,':')]: ax.axvline(t,color='k',ls=l,lw=1,label=f'cutoff {t}')
ax.set_yticks(range(3),C_); ax.set_ylabel('actual level'); ax.set_xlabel('High-vs-rest SVM score (validation)'); ax.legend()
plt.tight_layout(); plt.savefig(OUT / 'q3_fig3.png',dpi=200); plt.close()

# 7. Final model, fixed above: polynomial d=2, C=1, OvR, largest score. Test used once.
for n,df in [('train',tr),('valid',va),('test',te)]:
    p = ovr.predict(df); v = metrics(df.level.values,p)
    print('FINAL',n,'err %.3f'%(1-v['acc']),{k:round(float(x),3) for k,x in v.items()},'van',van(df.level.values,p)); print(confusion(df.level,p))
