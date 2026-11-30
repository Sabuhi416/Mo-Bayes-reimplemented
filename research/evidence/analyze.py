import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
O=Path(__file__).parent/"results"
rng=np.random.default_rng(42)
def metrics(d,ix):
    def arr(k):return d[k].to_numpy()[ix]
    p,y=arr("confidence"),arr("correct")
    def mean(a):return a.mean(axis=1)
    def ratio(a,b):
        den=arr(b).sum(axis=1)
        return arr(a).sum(axis=1)/np.where(den,den,np.nan)
    bins=np.minimum((10*p).astype(int),9)
    out=dict(accuracy=mean(y),confidence=mean(p),bias=mean(p-y),ece=sum(abs(mean((bins==j)*(p-y))) for j in range(10)))
    for k in ("log_loss","questions","wrong_commit","loss","threshold_questions","reached","immediate_shift","commit"):
        if k in d:out[k]=mean(arr(k))
    if "questions" in d:
        for k,a,b in [('retention','retained','spoken'),('numeric_retention','numeric_kept','numeric_spoken'),('clarification','clarifications','questions'),('clarify_per_opportunity','clarifications','opportunities')]:
            out[k]=ratio(a,b)
    return out
rows=[]; contrasts=[]
def record(dst,meta,x):
    for k,v in x.items():
        lo,hi=np.nanpercentile(v[1:],[2.5,97.5])
        dst.append(dict(**meta,metric=k,estimate=v[0],low=lo,high=hi))
a=pd.read_csv(O/'adaptive_cases.csv')
e=pd.read_csv(O/'external_cases.csv')
for sim,d in [('controlled',a),*e.groupby('simulator')]:
    n=d.patient.nunique()
    ix=np.vstack([np.arange(n),rng.integers(n,size=(2000,n))])
    cache={}
    for (m,c),g in d.groupby(['method','condition']):
        g=g.sort_values('patient')
        assert len(g)==n and g.patient.is_unique
        cache[m,c]=metrics(g,ix)
        record(rows,dict(simulator=sim,method=m,condition=c),cache[m,c])
    for (m,c),v in cache.items():
        other=('volunteer' if sim=='controlled' else 'observed')
        for ref in ([(m,other)] if c in ('repeat','echo') else [])+([('naive',c)] if m=='ledger' else []):
            record(contrasts,dict(simulator=sim,method=m,condition=c,reference='/'.join(ref)),{k:z-cache[ref][k] for k,z in v.items()})
pd.DataFrame(rows).to_csv(O/'metrics.csv',index=False)
pd.DataFrame(contrasts).to_csv(O/'paired.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,(sim,d) in zip(axes,[('Controlled',a[a.condition=='repeat']),*e[e.condition=='echo'].groupby('simulator')]):
    ax.plot([0,1],[0,1],':',color='gray')
    for m in ['naive','ledger','corroborate']:
        g=d[d.method==m]
        pts=g.groupby(np.minimum((10*g.confidence).astype(int),9)).agg(x=('confidence','mean'),y=('correct','mean'),n=('correct','size'))
        ax.plot(pts.x,pts.y,label=m);ax.scatter(pts.x,pts.y,s=pts.n**.5*3)
    ax.set(title=sim,xlabel='Mean predicted confidence',xlim=(0,1.01),ylim=(-.02,1.02))
axes[0].set_ylabel('Observed top-1 accuracy');axes[-1].legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'reliability.png',dpi=180)
# Cross-fitted correctness prediction including continuous confidence and fixed policy/condition.
X=pd.get_dummies(a[['method','condition']],dtype=float);X['confidence']=a.confidence
pred=[]
for extra in [False,True]:
    if extra:
        X['retention']=a.retained/a.spoken;X['clarification']=a.clarifications/a.questions
    p=np.zeros(len(a))
    for train,test in GroupKFold(5).split(X,groups=a.patient):
        model=LogisticRegression(max_iter=500).fit(X.iloc[train],a.correct.iloc[train])
        p[test]=model.predict_proba(X.iloc[test])[:,1]
    pred.append((p-a.correct)**2)
delta=(pred[1]-pred[0]).groupby(a.patient).mean().to_numpy()
boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(axis=1)
print('Brier scores and paired difference',*[v.mean() for v in pred],delta.mean(),np.quantile(boot,[.025,.975]))
pd.DataFrame([dict(base=pred[0].mean(),augmented=pred[1].mean(),difference=delta.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975),wrong_commit_patients=a.loc[a.wrong_commit==1,'patient'].nunique())]).to_csv(O/'prediction.csv',index=False)
