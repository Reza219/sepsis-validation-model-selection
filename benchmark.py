"""Primary paired selection runner. Real data not yet available; see protocol."""
import argparse, json, csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

SEED=20261209
# Deterministic simplicity order: family first, then representation, then config.
def candidates():
    settings={
      'LR':[dict(C=c) for c in (.05,.2,1,5,20)],
      'HGB':[dict(max_leaf_nodes=l,min_samples_leaf=m) for l,m in [(7,40),(15,40),(15,20),(31,20),(63,10)]],
      'RF':[dict(max_depth=d,min_samples_leaf=m) for d,m in [(3,20),(6,20),(10,10),(None,10),(None,2)]],
      'ET':[dict(max_depth=d,min_samples_leaf=m) for d,m in [(3,20),(6,20),(10,10),(None,10),(None,2)]]}
    return [dict(id=f'{family}_{rep}_{k}',family=family,rep=rep,params=params) for family,ps in settings.items() for rep in ('current','temporal') for k,params in enumerate(ps)]

def estimator(c,jobs,seed):
    f=c['family']; kw=c['params']
    if f=='LR': return LogisticRegression(max_iter=600,solver='lbfgs',**kw)
    if f=='HGB': return HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,l2_regularization=1,early_stopping=False,random_state=seed,**kw)
    klass=RandomForestClassifier if f=='RF' else ExtraTreesClassifier
    return klass(n_estimators=64,n_jobs=jobs,max_features='sqrt',random_state=seed,**kw)

def predict(X,y,weights,tr,te,c,jobs,seed):
    im=SimpleImputer(strategy='median',keep_empty_features=True); z=im.fit_transform(X[tr]); v=im.transform(X[te])
    if c['family']=='LR':
        scale=StandardScaler(); z=scale.fit_transform(z); v=scale.transform(v)
    w=weights[tr].astype(float).copy(); yy=y[tr]
    for k in (0,1):
        kix=yy==k
        if not kix.any(): raise ValueError('training fold lacks class '+str(k))
        w[kix]/=w[kix].sum()
    w*=len(w)/w.sum(); model=estimator(c,jobs,seed); model.fit(z,yy,sample_weight=w)
    return model.predict_proba(v)[:,1].astype(np.float32)

def ap(y,s,w): return float(average_precision_score(y,s,sample_weight=w))

def secondary(y,s,g):
    vals=[]
    # IDs sorted in arrays; use contiguous boundaries.
    for ix in np.split(np.arange(len(g)),np.flatnonzero(np.diff(g))+1):
        if y[ix].min()==0 and y[ix].max()==1: vals.append(average_precision_score(y[ix],s[ix]))
    return float(np.mean(vals)) if vals else float('nan')

def allocate(n,counts):
    # Largest remainder allocation (stable site order).
    counts=np.array(counts); raw=n*counts/counts.sum(); a=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-a),kind='stable')[:n-a.sum()]: a[i]+=1
    if np.any(a>counts): raise ValueError('Insufficient patients in stratum')
    return a

def draw(reservoir,p,events,seed):
    rng=np.random.default_rng(seed); subset=[]
    nc=int(p.case.iloc[reservoir].sum()); nn=len(reservoir)-nc
    targets={1:events,0:int(round(events*nn/nc))}
    if events>nc or targets[0]>nn: raise ValueError(f'Insufficient events or controls for {events}')
    for k in (0,1):
        pools=[reservoir[(p.case.iloc[reservoir].to_numpy()==k)&(p.site.iloc[reservoir].to_numpy()==site)] for site in ('A','B')]
        counts=[len(pool) for pool in pools]; alloc=allocate(targets[k],counts)
        # Reinitialize with the same per-stratum seed for nested samples.
        for j,(pool,m) in enumerate(zip(pools,alloc)):
            r=np.random.default_rng(seed+100*k+j); subset.extend(r.permutation(pool)[:m])
    return np.array(sorted(subset),int)

def run(prepared,out,events=(25,100,400,1000),reps=5,jobs=2,smoke=False):
    prepared=Path(prepared); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((prepared/'manifest.json').read_text()); p=pd.read_csv(prepared/'patients.csv'); X=np.load(prepared/'X.npy',mmap_mode='r'); r=np.load(prepared/'rows.npz'); y,g,t=(r[k] for k in ('y','g','t'))
    if smoke and not manifest['synthetic']: raise ValueError('Smoke mode is synthetic only')
    if not smoke and (manifest['synthetic'] or manifest['allow_partial']): raise ValueError('Full benchmark requires complete real dataset')
    if not smoke and (tuple(events)!=(25,100,400,1000) or reps!=5): raise ValueError('Full v1 protocol fixes event counts and repetitions')
    if (out/'run_manifest.json').exists(): raise FileExistsError('Choose a new output directory')
    cands=candidates(); assert len(cands)==40
    ids=[c['id'] for c in cands]; strata=p.site.astype(str)+'_'+p.case.astype(str)
    reservoir,test=next(StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(p,strata))
    weights=1/np.bincount(g)[g]; te=np.flatnonzero(np.isin(g,test)); assert len(np.unique(y[te]))==2
    np.savez(out/'test_rows.npz',rows=te,patient=g[te],y=y[te],t=t[te],weights=weights[te],test_patients=test,reservoir=reservoir)
    (out/'run_manifest.json').write_text(json.dumps(dict(protocol='v1',smoke=smoke,events=list(events),reps=reps,candidates=cands,seed=SEED,primary_metric='patient-balanced pooled AP'),indent=2))
    for rep in range(reps):
        for ne in events:
            seed=SEED+1000*(rep+1); dev=draw(reservoir,p,ne,seed); dr=np.flatnonzero(np.isin(g,dev)); assert not np.intersect1d(g[dr],g[te]).size
            yy=y[dr]; ww=weights[dr]; gg=g[dr]; row=np.full(len(dr),-1); group=np.full(len(dr),-1)
            for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+10).split(dr,yy)): row[v]=f
            for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+20).split(dev,strata.iloc[dev])): group[np.isin(gg,dev[v])]=f
            assert np.all(row>=0) and np.all(group>=0)
            for f in range(3): assert not np.intersect1d(gg[group==f],gg[group!=f]).size
            oof=np.zeros((2,len(cands),len(dr)),np.float32); outer=np.zeros((len(cands),len(te)),np.float32)
            metrics=[]; fold_scores=np.zeros((len(cands),3)); subdir=out/f'rep{rep:02d}_events{ne:04d}'; subdir.mkdir(exist_ok=False)
            # Read only selected records, keeping development and test positions explicit.
            both=np.r_[dr,te]; A=np.asarray(X[both]); Y=y[both]; W=weights[both]; nd=len(dr); trall=np.arange(nd); teall=np.arange(nd,len(both))
            with threadpool_limits(limits=jobs):
                for ci,c in enumerate(cands):
                    Z=A[:,:manifest['compact_dim']] if c['rep']=='current' else A
                    for j,ass in enumerate((row,group)):
                        for f in range(3):
                            tr=np.flatnonzero(ass!=f); va=np.flatnonzero(ass==f)
                            oof[j,ci,va]=predict(Z,Y,W,tr,va,c,jobs,seed+f)
                            if j==1: fold_scores[ci,f]=ap(yy[va],oof[j,ci,va],ww[va])
                    outer[ci]=predict(Z,Y,W,trall,teall,c,jobs,seed+100)
                    metrics.append(dict(candidate=c['id'],family=c['family'],representation=c['rep'],row_ap=ap(yy,oof[0,ci],ww),group_ap=ap(yy,oof[1,ci],ww),test_ap=ap(y[te],outer[ci],weights[te]),test_pooled_ap=ap(y[te],outer[ci],np.ones(len(te))),test_within_case_ap=secondary(y[te],outer[ci],g[te])))
            df=pd.DataFrame(metrics); df.to_csv(subdir/'candidates.csv',index=False)
            ri=int(df.row_ap.argmax()); gi=int(df.group_ap.argmax()); se=float(fold_scores[gi].std(ddof=1)/np.sqrt(3)); si=int(np.flatnonzero(df.group_ap.to_numpy()>=df.group_ap.iloc[gi]-se)[0]); li=ids.index('LR_temporal_0'); hi=ids.index('HGB_temporal_3'); oracle=float(df.test_ap.max())
            picks={'row':ri,'group':gi,'group_1se':si,'fixed_linear':li,'fixed_hgb':hi}
            summary=[]
            for method,ci in picks.items(): summary.append(dict(rep=rep,events=ne,n_development=len(dev),method=method,candidate=ids[ci],family=cands[ci]['family'],test_ap=float(df.test_ap.iloc[ci]),regret=oracle-float(df.test_ap.iloc[ci]),test_prevalence=float(np.average(y[te],weights=weights[te]))))
            pd.DataFrame(summary).to_csv(subdir/'selections.csv',index=False)
            np.savez_compressed(subdir/'predictions.npz',dev_rows=dr,dev_patients=dev,row=row,group=group,oof=oof,outer=outer,group_fold_ap=fold_scores)
            print(f'Completed rep={rep} events={ne}, row={ids[ri]}, group={ids[gi]}',flush=True)
    selected=pd.concat([pd.read_csv(f) for f in sorted(out.glob('rep*/selections.csv'))],ignore_index=True); selected.to_csv(out/'selections.csv',index=False)
    print(selected.groupby(['events','method'])[['test_ap','regret']].mean())

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--prepared',default='prepared'); p.add_argument('--out',default='results'); p.add_argument('--jobs',type=int,default=2); a=p.parse_args(); run(a.prepared,a.out,jobs=a.jobs)
