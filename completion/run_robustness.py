"""Post-discovery, fixed reduced-grid repeated outer experiment. Windows-safe.
No modifications to prepared/ or original results. See COMPLETION_PROTOCOL.md.
"""
import argparse, hashlib, json, os, platform, time, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy, threadpoolctl
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from scipy.stats import spearmanr
from benchmark import candidates, draw, predict, ap, secondary
from verify_completed import weighted_ap

SEED=20261210
SPLITS=tuple(range(15))
COUNTS=(25,100,400,1000)
IDS=('LR_temporal_0','LR_temporal_4','HGB_temporal_0','HGB_temporal_3',
     'RF_temporal_0','RF_temporal_4','ET_temporal_0','ET_temporal_4')
C=[c for c in candidates() if c['id'] in IDS]
assert tuple(c['id'] for c in C)==IDS
BLOCK_SPLITS=(0,3,6,9,12)
W=None

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_npz(path,**kw):
    path=Path(path); tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**kw); os.replace(tmp,path)

def csv_save(df,path):
    path=Path(path); tmp=path.with_suffix('.tmp.csv'); df.to_csv(tmp,index=False); os.replace(tmp,path)

def save_match(path,**kw):
    if path.exists():
        with np.load(path,allow_pickle=False) as x:
            if set(x.files)!=set(kw): raise ValueError(f'Unexpected fields in {path}')
            for k,v in kw.items(): np.testing.assert_array_equal(x[k],v,err_msg=f'{path}: {k}')
    else: atomic_npz(path,**kw)

def manifest(prepared,out,smoke=False):
    man=json.loads((prepared/'manifest.json').read_text())
    if smoke:
        assert man['synthetic']
    else:
        assert not man['synthetic'] and not man['allow_partial']
        assert man['retained']==39895 and man['n_cases']==2491 and man['n_rows']==1313008
    m=dict(protocol='completion-v1',seed=SEED,splits=list(SPLITS),counts=list(COUNTS),block_splits=list(BLOCK_SPLITS),grid=C,
           smoke=smoke,inputs={n:sha(prepared/n) for n in ('X.npy','rows.npz','patients.csv','manifest.json','audit.csv')},
           code={n:sha(Path(__file__).parent/n) for n in ('run_robustness.py','benchmark.py','verify_completed.py')},
           environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,threadpoolctl=threadpoolctl.__version__))
    out.mkdir(parents=True,exist_ok=True); path=out/'run_manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=m: raise ValueError('Run manifest changed. Use a new output directory.')
    else: path.write_text(json.dumps(m,indent=2))

def setup(prepared,out,split,events,threads,smoke=False,persist=True):
    prepared=Path(prepared); out=Path(out)
    p=pd.read_csv(prepared/'patients.csv'); X=np.load(prepared/'X.npy',mmap_mode='r');
    with np.load(prepared/'rows.npz') as r: y,g,t=(r[k] for k in ('y','g','t'))
    assert len(X)==len(y)==len(g)==len(t) and np.array_equal(np.unique(g),np.arange(len(p)))
    assert np.all(np.diff(g)>=0)
    strata=p.site.astype(str)+'_'+p.case.astype(str)
    seed=SEED+10000*(split+1)
    reservoir,test=next(StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(p,strata))
    dev=draw(reservoir,p,events,seed+101); dr=np.flatnonzero(np.isin(g,dev)); te=np.flatnonzero(np.isin(g,test)); gg=g[dr]; yy=y[dr]
    assert np.intersect1d(dev,test).size==0 and int(p.case.iloc[dev].sum())==events
    weights=1/np.bincount(g)[g]
    row=np.full(len(dr),-1); group=np.full(len(dr),-1)
    for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+10).split(dr,yy)): row[v]=f
    for f,(_,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+20).split(dev,strata.iloc[dev])): group[np.isin(gg,dev[v])]=f
    ass={'row':row,'group':group}
    if (split in BLOCK_SPLITS and events in (400,1000)) or smoke:
        # Per-stay chronological contiguous thirds; random cyclic fold labels.
        # No embargo; remains a same-stay interpolation diagnostic.
        block=np.full(len(dr),-1); rng=np.random.default_rng(seed+30)
        for ix in np.split(np.arange(len(dr)),np.flatnonzero(np.diff(gg))+1):
            assert np.all(np.diff(t[dr[ix]])>0)
            shift=int(rng.integers(3))
            for j,b in enumerate(np.array_split(ix,3)): block[b]=(j+shift)%3
        ass['block']=block
    counts=[]
    for name,a in ass.items():
        assert np.all(np.isin(a,[0,1,2]))
        for f in range(3):
            tr=a!=f; va=~tr
            if len(np.unique(yy[tr]))!=2 or len(np.unique(yy[va]))!=2: raise ValueError(f'Both classes required: {split},{events},{name},{f}')
            gt=np.unique(gg[tr]); gv=np.unique(gg[va]); pt=np.unique(gg[tr&(yy==1)]); pv=np.unique(gg[va&(yy==1)])
            if name=='group': assert not np.intersect1d(gt,gv).size
            counts.append(dict(split=split,events=events,scheme=name,fold=f,train_rows=int(tr.sum()),val_rows=int(va.sum()),train_stays=len(gt),val_stays=len(gv),shared_stays=len(np.intersect1d(gt,gv)),train_positive_stays=len(pt),val_positive_stays=len(pv),shared_positive_stays=len(np.intersect1d(pt,pv)),train_positive_hours=int(yy[tr].sum()),val_positive_hours=int(yy[va].sum())))
    parent=out/f'split{split:02d}'; parent.mkdir(exist_ok=True)
    sub=parent/f'events{events:04d}'; sub.mkdir(exist_ok=True)
    save_match(parent/'test.npz',rows=te,stays=test,reservoir=reservoir,y=y[te],g=g[te],weights=weights[te])
    save_match(sub/'assignments.npz',rows=dr,stays=dev,**ass)
    if persist: csv_save(pd.DataFrame(counts),sub/'fold_counts.csv')
    return dict(X=X,y=y,g=g,w=weights,dr=dr,te=te,ass=ass,seed=seed,sub=sub,split=split,events=events,threads=threads)

def init(prepared,out,split,events,threads,smoke):
    global W
    W=setup(prepared,out,split,events,threads,smoke,persist=False)

def fit(ci):
    d=W; c=C[ci]; start=time.perf_counter(); dr,te=d['dr'],d['te']; nd=len(dr); both=np.r_[dr,te]
    Z=np.asarray(d['X'][both]); Y=d['y'][both]; ww=d['w'][both]
    oof=np.full((len(d['ass']),nd),np.nan,dtype=np.float32)
    with threadpoolctl.threadpool_limits(limits=d['threads']):
        for j,(name,a) in enumerate(d['ass'].items()):
            for f in range(3):
                tr=np.flatnonzero(a!=f); va=np.flatnonzero(a==f)
                oof[j,va]=predict(Z,Y,ww,tr,va,c,d['threads'],d['seed']+f)
        outer=predict(Z,Y,ww,np.arange(nd),np.arange(nd,len(both)),c,d['threads'],d['seed']+100)
    assert np.isfinite(oof).all() and np.isfinite(outer).all()
    atomic_npz(d['sub']/f'c{ci:02d}.npz',candidate_id=c['id'],schemes=np.array(list(d['ass'])),oof=oof,outer=outer,elapsed_s=time.perf_counter()-start,threads=d['threads'])
    print(f"split={d['split']} events={d['events']} {c['id']} done {time.perf_counter()-start:.1f}s",flush=True)
    return ci

def finalize(d):
    dr,te=d['dr'],d['te']; yy=d['y'][dr]; w=d['w'][dr]; y=d['y'][te]; tw=d['w'][te]; gg=d['g'][te]
    records=[]; cases=[ix for ix in np.split(np.arange(len(te)),np.flatnonzero(np.diff(gg))+1) if np.unique(y[ix]).size==2]
    for i,c in enumerate(C):
        with np.load(d['sub']/f'c{i:02d}.npz') as f:
            assert str(f['candidate_id'])==c['id'] and list(f['schemes'])==list(d['ass'])
            o=f['oof']; s=f['outer']; assert o.shape==(len(d['ass']),len(dr)) and s.shape==(len(te),) and np.isfinite(o).all() and np.isfinite(s).all()
            rec=dict(split=d['split'],events=d['events'],candidate=c['id'],family=c['family'],test_ap=weighted_ap(y,s,tw),test_pooled_ap=weighted_ap(y,s,np.ones(len(y))),test_within_case_ap=float(np.mean([weighted_ap(y[ix],s[ix],np.ones(len(ix))) for ix in cases])),test_prevalence=float(np.average(y,weights=tw)))
            np.testing.assert_allclose(rec['test_ap'],ap(y,s,tw),atol=2e-10,rtol=0)
            for j,(name,a) in enumerate(d['ass'].items()):
                score=weighted_ap(yy,o[j],w); np.testing.assert_allclose(score,ap(yy,o[j],w),atol=2e-10,rtol=0)
                folds=[weighted_ap(yy[a==k],o[j,a==k],w[a==k]) for k in range(3)]
                rec.update({f'{name}_ap':score,f'{name}_mean_ap':float(np.mean(folds)),f'{name}_se':float(np.std(folds,ddof=1)/np.sqrt(3))})
                for k,v in enumerate(folds):rec[f'{name}_fold{k}_ap']=v
            records.append(rec)
    df=pd.DataFrame(records); ids=df.candidate.tolist(); picks={}
    for name in d['ass']:
        picks[name]=int(df[f'{name}_ap'].idxmax()); picks[name+'_foldmean']=int(df[f'{name}_mean_ap'].idxmax())
    gi=picks['group']; picks['group_1se']=int(np.flatnonzero(df.group_ap>=df.group_ap.iloc[gi]-df.group_se.iloc[gi])[0]); picks.update(fixed_hgb=ids.index('HGB_temporal_3'),fixed_linear=ids.index('LR_temporal_0'))
    rows=[]; best=df.test_ap.max()
    for method,i in picks.items():
        r=df.iloc[i].to_dict(); fb=df.loc[df.family==r['family'],'test_ap'].max(); r.update(method=method,regret=best-r['test_ap'],family_regret=best-fb,config_regret=fb-r['test_ap']); rows.append(r)
    csv_save(df,d['sub']/'candidates.csv'); csv_save(pd.DataFrame(rows),d['sub']/'selections.csv')
    print(f"VERIFIED split {d['split']} events {d['events']}: {len(df)} candidates, {len(picks)} choices",flush=True)

def run_cell(prepared,out,split,events,workers,threads,smoke=False):
    global W
    W=setup(prepared,out,split,events,threads,smoke)
    todo=[i for i in range(len(C)) if not (W['sub']/f'c{i:02d}.npz').exists()]
    if todo and workers>1:
        # Spawn on both systems to exercise Windows-compatible initialization.
        with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(str(prepared),str(out),split,events,threads,smoke)) as pool:
            for _ in pool.imap_unordered(fit,todo,chunksize=1): pass
    else:
        for i in todo: fit(i)
    finalize(W)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--prepared',default='prepared'); a.add_argument('--out',default='robustness_v1'); a.add_argument('--workers',type=int,default=2); a.add_argument('--threads',type=int,default=1); a.add_argument('--split',type=int,choices=SPLITS); a.add_argument('--events',type=int,choices=COUNTS); args=a.parse_args()
    if min(args.workers,args.threads)<1: a.error('workers/threads must be >=1')
    prepared=Path(args.prepared); out=Path(args.out)
    manifest(prepared,out)
    for split in (SPLITS if args.split is None else (args.split,)):
        for events in (COUNTS if args.events is None else (args.events,)):
            sub=out/f'split{split:02d}'/f'events{events:04d}'
            if (sub/'selections.csv').exists() and (sub/'candidates.csv').exists() and all((sub/f'c{i:02d}.npz').exists() for i in range(len(C))):
                print(f'Skip complete split {split} events {events}',flush=True); continue
            run_cell(prepared,out,split,events,args.workers,args.threads)
    print('Requested cells complete. Run collect_robustness.py for summary and final inventory.',flush=True)
if __name__=='__main__':
    mp.freeze_support(); main()
