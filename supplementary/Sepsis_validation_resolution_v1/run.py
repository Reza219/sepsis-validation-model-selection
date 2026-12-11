from pathlib import Path
import argparse, io, json, zipfile, hashlib
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import average_precision_score

@njit
def aps(counts,g,y,w,ends):
    a=np.empty(len(counts))
    for i in range(len(counts)):
        tp=0.; total=0.; dt=0.; area=0.
        for j in range(len(g)):
            v=counts[i,g[j]]
            if v!=0.:
                weight=v*w[j]
                total+=weight
                if y[j]:
                    tp+=weight; dt+=weight
            if ends[j]:
                if dt>0.:
                    area+=dt*tp/total
                    dt=0.
        a[i]=area/tp if tp>0 else 0.
    return a

def calc(pred,counts,g,y,w):
    ii=np.argsort(-pred,kind='stable')
    s=pred[ii]
    return aps(counts,np.ascontiguousarray(g[ii]),np.ascontiguousarray(y[ii]),np.ascontiguousarray(w[ii]),np.r_[s[1:]!=s[:-1],True])

def npz(z,name):
    return np.load(io.BytesIO(z.read(name)))

def allocate(sizes,k):
    ideal=np.asarray(sizes)*k/sum(sizes)
    n=np.floor(ideal).astype(int)
    for j in np.argsort(-(ideal-n))[:k-n.sum()]: n[j]+=1
    assert n.sum()==k and np.all(n>0) and np.all(n<=sizes)
    return n

def setup(data):
    z=zipfile.ZipFile(data/'Sepsis_validation_400event_first_v1.zip')
    with npz(z,'results/test_rows.npz') as a:
        pat,g=np.unique(a['patient'],return_inverse=True)
        y=a['y'].astype(bool)
        w=a['weights'].astype(float)
    m=json.loads(z.read('results/run_manifest.json'))
    z.close()
    df=pd.read_csv(Path(__file__).resolve().parent/'input'/'patients.csv').iloc[pat]
    site=df.site.to_numpy()
    case=df.case.to_numpy()
    strata=[np.flatnonzero((site==s)&(case==c)) for c in [0,1] for s in ['A','B']]
    assert len(pat)==9974 and case.sum()==622
    np.testing.assert_allclose(np.bincount(g,weights=w),1,atol=1e-12)
    return pat,g,y,w,strata,m

def splits(strata):
    n=sum(map(len,strata))
    all_s=[]
    cells=[(design,k,15*k if design=='matched' else 4500) for design in ['matched','fixed_controls'] for k in [10,25,50,100,200,300]]
    for split in range(2):
        rng=np.random.default_rng(20261210+split)
        pool=[rng.permutation(st)[:len(st)//2] for st in strata]
        valid=np.concatenate(pool)
        isvalid=np.zeros(n,bool); isvalid[valid]=True
        counts=np.zeros((len(cells)*32,n),np.float32)
        for rep in range(32):
            perm=[rng.permutation(v) for v in pool]
            for j,(design,k,nneg) in enumerate(cells):
                nums=np.r_[allocate([len(v) for v in pool[:2]],nneg),allocate([len(v) for v in pool[2:]],k)]
                for v,ps,num in zip(pool,perm,nums):
                    counts[rep*len(cells)+j,ps[:num]]=len(v)/num
        all_s.append((isvalid,counts))
    return cells,all_s

def run(data,out,rep):
    out.mkdir(parents=True, exist_ok=True)
    pat,g,y,w,strata,m=setup(data)
    cells,all_s=splits(strata)
    candidate=[c['id'] for c in m['candidates']]
    base=candidate.index('HGB_temporal_3')
    src=data/('Sepsis_validation_400event_first_v1.zip' if rep==0 else 'Sepsis_validation_400event_second_v2.zip')
    z=zipfile.ZipFile(src)
    assert len(candidate)==40
    splitdata=[]
    for valid,counts in all_s:
        mask=valid[g]
        splitdata.append((mask,counts, np.ones((1,len(pat)),np.float32)))
    select=np.empty((2,32*len(cells),40))
    test=np.empty((2,40))
    checks=[]
    for j in range(40):
        with npz(z,f'results/rep{rep:02d}_events0400/c{j:02d}.npz') as a:
            assert str(a['candidate_id'])==candidate[j]
            pred=a['outer']
        for s,(mask,counts,ones) in enumerate(splitdata):
            select[s,:,j]=calc(pred[mask],counts,g[mask],y[mask],w[mask])
            test[s,j]=calc(pred[~mask],ones,g[~mask],y[~mask],w[~mask])[0]
            if j in [0,15,29,39]:
                for i in [0,5,6,11,127,383]:
                    weight=w[mask]*counts[i,g[mask]]
                    ok=weight>0
                    expect=average_precision_score(y[mask][ok],pred[mask][ok],sample_weight=weight[ok])
                    actual=select[s,i,j]
                    np.testing.assert_allclose(actual,expect,atol=1e-10,rtol=0)
                    checks.append(dict(fit_rep=rep,split=s,candidate=candidate[j],subset=i,actual=actual,sklearn=expect,abs_error=abs(actual-expect)))
                expect=average_precision_score(y[~mask],pred[~mask],sample_weight=w[~mask])
                np.testing.assert_allclose(test[s,j],expect,atol=1e-10,rtol=0)
                checks.append(dict(fit_rep=rep,split=s,candidate=candidate[j],subset=-1,actual=test[s,j],sklearn=expect,abs_error=abs(test[s,j]-expect)))
    z.close()
    records=[]
    for s in range(2):
        oracle=np.max(test[s]); fixed=test[s,base]
        for i in range(select.shape[1]):
            design,k,nneg=cells[i%len(cells)]
            j=int(np.argmax(select[s,i]))
            records.append(dict(fit_rep=rep,split=s,subset_rep=i//len(cells),design=design,cases=k,controls=nneg,
                                candidate=candidate[j],family=m['candidates'][j]['family'],val_ap=select[s,i,j],eval_ap=test[s,j],
                                regret=oracle-test[s,j],fixed_ap=fixed,oracle_ap=oracle,gain=test[s,j]-fixed,
                                eval_best_candidate=candidate[int(np.argmax(test[s]))]))
    pd.DataFrame(records).to_csv(out/f'selections_rep{rep}.csv',index=False)
    pd.DataFrame(checks).to_csv(out/f'verification_rep{rep}.csv',index=False)
    np.savez_compressed(out/f'scores_rep{rep}.npz',validation=select,evaluation=test,candidates=candidate)
    if rep==0:
        np.savez_compressed(out/'split_design.npz',patients=pat,validation_membership=np.stack([v for v,c in all_s]),counts=np.stack([c for v,c in all_s]),designs=np.array(cells,dtype=str))
    print(f'Completed fitted grid {rep}: {len(records)} selection decisions; {len(checks)} AP checks')

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--data',type=Path,default=Path('/mnt/data'))
    pa.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    pa.add_argument('--rep',type=int,choices=[0,1],required=True)
    a=pa.parse_args()
    run(a.data,a.out,a.rep)
