"""
Data Mining Project 07 - Question 4: Checking both predictions
Run from the repository root or any working directory: python Question-4/Code/q4_final.py
The two final models are exactly those fixed in Questions 2 and 3.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "Question-4" / "Figures"
RESULTS = ROOT / "Question-4" / "Results"
FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
from sklearn.svm import SVC
d = pd.read_csv(ROOT / "data" / "raw" / "Bikes_07.csv")
F = ['temp','rain','wind','classes','people','bikes']; C_ = ['Low','Mid','High']
tr, va, te = [d[d['set']==s].reset_index(drop=True) for s in ('train','valid','test')]
fill = tr[F].median(); fill['temp'] = tr.temp.mean()
A = tr[F].fillna(fill); m, s = A.mean(), A.std(ddof=0)
z = lambda df: (df[F].fillna(fill)-m)/s
# Q2: linear regression on six inputs + bikes^2 (normal equation)
raw = lambda df: np.column_stack([z(df).values, z(df).bikes.values**2])
am, asd = raw(tr).mean(0), raw(tr).std(0)
X = lambda df: np.column_stack([np.ones(len(df)), (raw(df)-am)/asd])
th = np.linalg.solve(X(tr).T@X(tr), X(tr).T@tr.rides.values)
# Q3: polynomial SVM, one vs rest, C=1
svm = {c: SVC(kernel='poly',degree=2,gamma=1/6,coef0=1,C=1).fit(z(tr).values, np.where(tr.level==c,1,-1)) for c in C_}
S = lambda df: np.column_stack([svm[c].decision_function(z(df).values) for c in C_])
t = te.copy()
t['rides_hat'] = X(te)@th
t['level_hat'] = np.array(C_)[S(te).argmax(1)]
e = t.rides - t.rides_hat
print('rides test RMSE %.2f MAE %.2f bias %.2f'%((e**2).mean()**.5, e.abs().mean(), e.mean()))
print(pd.crosstab(t.level, t.level_hat).reindex(index=C_,columns=C_))
# actual rentals are used only from here on, after the level predictions
t['net'] = t.bikes - t.rides                       # opening count minus rentals
def bounds(r):
    lo, hi = {'Low':(0,7),'Mid':(8,32),'High':(33,40)}[r.level]
    return max(0, lo-r.net), hi-r.net
for day in ['D2884','D9923']:
    r = t[t.day==day].iloc[0]
    print(r[['day',*F,'rides','rides_hat','level','level_hat','net']].to_dict(), 'returns',bounds(r), 'scores',dict(zip(C_,S(te[te.day==day])[0].round(3))))
def band(x): return pd.cut(x,[-999,-1,7,32,999],labels=['net<0','0..7','8..32','>32'])
for n,df in [('train',tr),('test',t)]:
    print(n); print(pd.crosstab(band(df.bikes-df.rides), df.level).reindex(columns=C_))
low = t[t.net<=7]; ce = low[low.level!='Low']
print('pattern: net<=7', len(low), 'counterexamples', len(ce), ce.level.value_counts().to_dict())
print(ce.sort_values(['level','net']).pipe(lambda q:q[['day',*F,'rides','rides_hat','net','level','level_hat']]).sort_values('net').head(12).to_string(index=False))
h = t[t.level=='High']
print('High days', len(h), 'net min/median/max', h.net.min(), h.net.median(), h.net.max(), 'missed', (h.level_hat!='High').sum())
print('net<=7 by predicted', ce.level_hat.value_counts().to_dict())
fig,ax = plt.subplots(figsize=(6.4,3.6))
rng = np.random.default_rng(0)
col = {'Low':'#2471a3','Mid':'#909497','High':'#c0392b'}
for i,c in enumerate(C_):
    v = t[t.level==c]; ax.scatter(v.net, i+rng.uniform(-.2,.2,len(v)), s=10, c=col[c])
ax.axvline(7.5, color='k', ls='--', lw=1); ax.set_yticks(range(3),C_)
for day in ['D2884','D9923']:
    r = t[t.day==day].iloc[0]; y = C_.index(r.level)
    ax.annotate(day,(r.net,y),(r.net,y+.38),ha='center',fontsize=8,arrowprops=dict(arrowstyle='->'))
ax.set_ylim(-.5,2.6); ax.set_xlabel('opening bikes - actual rentals (test days)'); ax.set_ylabel('actual level')
plt.tight_layout(); plt.savefig(FIGURES / 'q4_fig1.png',dpi=200)

# How much can (opening count, actual rentals) recover? k nearest TRAINING days, k chosen on validation
g = ['bikes','rides']; gm, gs = tr[g].mean(), tr[g].std(ddof=0)
def knn(df,k):
    a = ((tr[g]-gm)/gs).values; b = ((df[g]-gm)/gs).values
    near = np.argsort(((b[:,None,:]-a[None,:,:])**2).sum(2),axis=1,kind='stable')[:,:k]
    return np.array([max(C_, key=lambda cls: np.sum(tr.level.values[idx] == cls)) for idx in near])
for k in (5,15,25,45):
    print('k',k,'valid acc %.3f'%np.mean(knn(va,k)==va.level))
    p = knn(t,k); print('   test acc %.3f'%np.mean(p==t.level), {c:int(((p==c)&(t.level==c)).sum()) for c in C_})
print('always Mid %.3f'%np.mean(t.level=='Mid'), 'SVM %.3f'%np.mean(t.level_hat==t.level))
# counterexample pattern: a test day with >=5 similar test days (bikes +-2, rides +-10), all with its level
rows = []
for i,r in t.iterrows():
    n = t[(t.index!=i) & ((t.bikes-r.bikes).abs()<=2) & ((t.rides-r.rides).abs()<=10)]
    rows.append((r.day, r.bikes, r.rides, r.level, r.level_hat, len(n), (n.level==r.level).mean() if len(n) else np.nan))
N = pd.DataFrame(rows,columns=['day','bikes','rides','level','pred','n','same'])
big = N[N.n>=5]; pure = big[big.same==1]
print('days with >=5 similar', len(big), 'all same level', len(pure), pure.level.value_counts().to_dict())
print(pure.sort_values('n',ascending=False).head(8).to_string(index=False))
print(N[N.day.isin(['D2884','D9923'])].to_string(index=False))
for day in ['D2884','D9923']:
    r=t[t.day==day].iloc[0]; print(t[((t.bikes-r.bikes).abs()<=2)&((t.rides-r.rides).abs()<=10)][['day','bikes','rides','level']].to_string(index=False))

# ---- Extra analysis for the full report ----
t['err'] = t.rides - t.rides_hat
x = t.groupby('level').agg(n=('day','size'), actual=('rides','mean'), pred=('rides_hat','mean'), bias=('err','mean'), mae=('err',lambda v:v.abs().mean()), rmse=('err',lambda v:(v**2).mean()**.5)).reindex(C_)
print('BYLEVEL'); print(x.round(2))
print('BYCORRECT', t.groupby(t.level==t.level_hat).err.apply(lambda v:round(v.abs().mean(),2)).to_dict())
r = np.array([bounds(a) for _,a in t.iterrows()]); t['rlo'],t['rhi']=r[:,0],r[:,1]
print('RETURNS', t.groupby('level')[['rides','bikes','rlo','rhi']].median().reindex(C_).to_dict('index'))
def knnf(df,k,g):
    mm, ss = tr[g].mean(), tr[g].std(ddof=0); a=((tr[g]-mm)/ss).values; b=((df[g]-mm)/ss).values
    near=np.argsort(((b[:,None,:]-a[None,:,:])**2).sum(2),axis=1,kind='stable')[:,:k]
    return np.array([max(C_, key=lambda cls: np.sum(tr.level.values[idx] == cls)) for idx in near])
for g_ in (['bikes'],['rides'],['bikes','rides']):
    best = max((5,15,25,45), key=lambda k: np.mean(knnf(va,k,g_)==va.level))
    p = knnf(t,best,g_); print('KNN',g_,best,'valid %.3f test %.3f'%(np.mean(knnf(va,best,g_)==va.level), np.mean(p==t.level)), {c:(int(((p==c)&(t.level==c)).sum()), int((p==c).sum())) for c in C_})
    if len(g_)==2:
        print(pd.crosstab(t.level,p).reindex(index=C_,columns=C_,fill_value=0))
for k in (5,15,25,45): print('K',k, round(np.mean(knn(va,k)==va.level),3))
for wb,wr in [(1,5),(2,10),(3,15)]:
    res=[]
    for i,q in t.iterrows():
        n=t[(t.index!=i)&((t.bikes-q.bikes).abs()<=wb)&((t.rides-q.rides).abs()<=wr)]
        if len(n)>=5: res.append((q.level,(n.level==q.level).all()))
    res=pd.DataFrame(res,columns=['l','p']); print('WIDTH',wb,wr,len(res),int(res.p.sum()),res[res.p].l.value_counts().to_dict())
for day in ['D2884','D9923','D1354']:
    q=t[t.day==day].iloc[0]; n=t[(t.day!=day)&((t.bikes-q.bikes).abs()<=2)&((t.rides-q.rides).abs()<=10)]
    print('NB',day,len(n),n.level.value_counts().to_dict(), q[F+['rides_hat','level','rlo','rhi']].to_dict())
fig,ax=plt.subplots(figsize=(5.6,4))
for c in ['Mid','Low','High']:
    v=t[t.level==c]; ax.scatter(v.rides,v.rides_hat,s=10,c=col[c],label=c)
lim=[t.rides.min()-5,t.rides.max()+5]; ax.plot(lim,lim,'k--',lw=1)
for day,off in [('D2884',(-45,12)),('D9923',(8,-22))]:
    q=t[t.day==day].iloc[0]; ax.annotate(day,(q.rides,q.rides_hat),(q.rides+off[0],q.rides_hat+off[1]),arrowprops=dict(arrowstyle='->'),fontsize=8)
ax.set_xlabel('actual rides (test)'); ax.set_ylabel('predicted rides'); ax.legend(title='actual level'); plt.tight_layout(); plt.savefig(FIGURES / 'q4_fig2.png',dpi=200)
t[['day','rides','rides_hat','level','level_hat']].round(1).to_csv(RESULTS / 'q4_test.csv',index=False)
