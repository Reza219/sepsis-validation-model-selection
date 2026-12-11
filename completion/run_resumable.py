"""Run subsets of frozen v1 design; checkpoint per candidate. Scheduling only.
Uses original benchmark.py estimators, weights, seeds, splits and metrics.
"""
import argparse, json, os, time, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from threadpoolctl import threadpool_limits
from benchmark import SEED, candidates, draw, predict, ap, secondary

COUNTS=(25,100,400,1000)
REPS=5
C=candidates()
W=None

def setup(prepared,out,rep,events):
    prepared=Path(prepared); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    man=json.loads((prepared/'manifest.json').read_text())
    if man['synthetic'] or man['allow_partial']: raise ValueError('Complete real data required')
    p=pd.read_csv(prepared/'patients.csv'); r=np.load(prepared/'rows.npz'); y,g,t=(r[k] for k in ('y','g','t'))
    X=np.load(prepared/'X.npy',mmap_mode='r'); weights=1/np.bincount(g)[g]
    strata=p.site.astype(str)+'_'+p.case.astype(str)
    reservoir,test=next(StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(p,strata))
    te=np.flatnonzero(np.isin(g,test)); seed=SEED+1000*(rep+1)
    dev=draw(reservoir,p,events,seed); dr=np.flatnonzero(np.isin(g,dev))
    yy=y[dr]; gg=g[dr]; row=np.full(len(dr),-1); group=np.full(len(dr),-1)
    for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+10).split(dr,yy)): row[v]=f
    for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+20).split(dev,strata.iloc[dev])): group[np.isin(gg,dev[v])]=f
    assert np.all(row>=0) and np.all(group>=0) and not np.intersect1d(dev,test).size
    assert p.case.iloc[dev].sum()==events
    for f in range(3): assert not np.intersect1d(gg[group==f],gg[group!=f]).size
    testmeta=dict(rows=te,patient=g[te],y=y[te],t=t[te],weights=weights[te],test_patients=test,reservoir=reservoir)
    runman=dict(protocol='v1',smoke=False,events=list(COUNTS),reps=REPS,candidates=C,seed=SEED,primary_metric='patient-balanced pooled AP',scheduler='per-candidate checkpoints')
    path=out/'run_manifest.json'
    if path.exists(): assert json.loads(path.read_text())==runman
    else: path.write_text(json.dumps(runman,indent=2))
    path=out/'test_rows.npz'
    if path.exists():
        with np.load(path) as old:
            for k,v in testmeta.items(): np.testing.assert_array_equal(old[k],v)
    else: np.savez_compressed(path,**testmeta)
    sub=out/f'rep{rep:02d}_events{events:04d}'; sub.mkdir(exist_ok=True)
    meta=dict(dev_rows=dr,dev_patients=dev,row=row,group=group)
    path=sub/'assignments.npz'
    if path.exists():
        with np.load(path) as old:
            for k,v in meta.items(): np.testing.assert_array_equal(old[k],v)
    else: np.savez_compressed(path,**meta)
    return dict(X=X,y=y,g=g,w=weights,dr=dr,te=te,seed=seed,row=row,group=group,dim=man['compact_dim'],sub=sub,dev=dev,rep=rep,events=events)

# Fork shares read-only arrays on Linux. Spawn initializes once per worker on Windows.
def init(prepared,out,rep,events,threads):
    global W
    W=setup(prepared,out,rep,events)
    W['threads']=threads

def atomic_npz(path,**kwargs):
    tmp=path.with_name(path.stem+'.tmp.npz'); np.savez_compressed(tmp,**kwargs); os.replace(tmp,path)

def candidate(ci):
    start=time.perf_counter(); c=C[ci]; d=W; dr,te=d['dr'],d['te']; seed=d['seed']; nd=len(dr)
    # Original code reads the development and test arrays in this order.
    # Compact candidates need only the compact columns.
    both=np.r_[dr,te]; Z=np.asarray(d['X'][both,:d['dim']] if c['rep']=='current' else d['X'][both]); Y=d['y'][both]; ww=d['w'][both]; yy=Y[:nd]; trall=np.arange(nd); teall=np.arange(nd,len(both));
    oof=np.empty((2,nd),np.float32); fold_scores=np.zeros(3)
    with threadpool_limits(limits=d['threads']):
        for j,ass in enumerate((d['row'],d['group'])):
            for f in range(3):
                tr=np.flatnonzero(ass!=f); va=np.flatnonzero(ass==f)
                oof[j,va]=predict(Z,Y,ww,tr,va,c,d['threads'],seed+f)
                if j==1: fold_scores[f]=ap(yy[va],oof[j,va],ww[va])
        outer=predict(Z,Y,ww,trall,teall,c,d['threads'],seed+100)
    metrics=dict(candidate=c['id'],family=c['family'],representation=c['rep'],row_ap=ap(yy,oof[0],ww[:nd]),group_ap=ap(yy,oof[1],ww[:nd]),test_ap=ap(Y[nd:],outer,ww[nd:]),test_pooled_ap=ap(Y[nd:],outer,np.ones(len(te))),test_within_case_ap=secondary(Y[nd:],outer,d['g'][te]))
    assert np.isfinite(oof).all() and np.isfinite(outer).all()
    sec=time.perf_counter()-start
    atomic_npz(d['sub']/f'c{ci:02d}.npz',candidate_id=c['id'],oof=oof,outer=outer,group_fold_ap=fold_scores,metrics=json.dumps(metrics),elapsed_s=sec)
    print(f"rep={d['rep']} events={d['events']} {c['id']} done {sec:.1f}s",flush=True)
    return ci

def finalize(d):
    sub=d['sub']; paths=[sub/f'c{ci:02d}.npz' for ci in range(len(C))]
    if not all(p.exists() for p in paths): return False
    metrics=[]; f=[]
    for i,path in enumerate(paths):
        with np.load(path) as a:
            assert str(a['candidate_id'])==C[i]['id']
            assert a['oof'].shape==(2,len(d['dr'])) and a['outer'].shape==(len(d['te']),)
            metrics.append(json.loads(str(a['metrics']))); f.append(a['group_fold_ap'])
    df=pd.DataFrame(metrics); df.to_csv(sub/'candidates.csv',index=False)
    ids=[c['id'] for c in C]; ri=int(df.row_ap.argmax()); gi=int(df.group_ap.argmax()); se=float(np.std(f[gi],ddof=1)/np.sqrt(3)); si=int(np.flatnonzero(df.group_ap.to_numpy()>=df.group_ap.iloc[gi]-se)[0]); li=ids.index('LR_temporal_0'); hi=ids.index('HGB_temporal_3'); oracle=float(df.test_ap.max())
    picks={'row':ri,'group':gi,'group_1se':si,'fixed_linear':li,'fixed_hgb':hi}; te=d['te']; records=[]
    for method,ci in picks.items(): records.append(dict(rep=d['rep'],events=d['events'],n_development=len(d['dev']),method=method,candidate=ids[ci],family=C[ci]['family'],test_ap=float(df.test_ap.iloc[ci]),regret=oracle-float(df.test_ap.iloc[ci]),test_prevalence=float(np.average(d['y'][te],weights=d['w'][te]))))
    pd.DataFrame(records).to_csv(sub/'selections.csv',index=False)
    print(pd.DataFrame(records).to_string(index=False),flush=True)
    return True

def main():
    global W
    p=argparse.ArgumentParser(); p.add_argument('--prepared',default='prepared'); p.add_argument('--out',default='results'); p.add_argument('--rep',type=int,choices=range(REPS),required=True); p.add_argument('--events',type=int,choices=COUNTS,required=True); p.add_argument('--workers',type=int,default=2); p.add_argument('--threads',type=int,default=1); p.add_argument('--max-candidates',type=int,default=40); args=p.parse_args()
    W=setup(args.prepared,args.out,args.rep,args.events); W['threads']=args.threads
    todo=[i for i in range(len(C)) if not (W['sub']/f'c{i:02d}.npz').exists()][:args.max_candidates]
    if todo:
        if args.workers==1:
            for i in todo: candidate(i)
        else:
            ctx=mp.get_context('fork' if os.name=='posix' else 'spawn'); kw={} if os.name=='posix' else dict(initializer=init,initargs=(args.prepared,args.out,args.rep,args.events,args.threads))
            with ctx.Pool(args.workers,**kw) as pool:
                for _ in pool.imap_unordered(candidate,todo,chunksize=1): pass
    complete=finalize(W); n=sum((W['sub']/f'c{i:02d}.npz').exists() for i in range(len(C)))
    print(f'Draw progress: {n}/40; complete={complete}',flush=True)

if __name__=='__main__':
    mp.freeze_support(); main()
