"""Complete the paired conditional test-stay bootstrap without refitting.

Uses the saved, verified 25/100-event and first two 400-event bootstrap
arrays. Runs only the missing 8 development draws. The optional numba
acceleration is not required; the NumPy fallback uses the locked environment.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT = HERE / 'input'
try:
    from numba import njit
except ImportError:
    njit = None

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def eval_numpy(counts, groups, y, w, ends):
    indices = np.flatnonzero(ends)
    out = np.empty(len(counts), dtype=float)
    for b, count in enumerate(counts):
        weighted = w * count[groups]
        den = np.cumsum(weighted)[indices]
        tp = np.cumsum(weighted * y)[indices]
        dt = np.diff(tp, prepend=0.)
        out[b] = np.sum(dt * np.divide(tp, den, out=np.zeros_like(tp), where=den>0)) / tp[-1] if tp[-1]>0 else 0.
    return out

def eval_loop(counts, groups, y, w, ends):
    out=np.empty(len(counts),dtype=np.float64)
    for b in range(len(counts)):
        tp=0.0
        denom=0.0
        dt=0.0
        accum=0.0
        for j in range(len(groups)):
            ww=w[j]*counts[b,groups[j]]
            denom+=ww
            if y[j]:
                tp+=ww
                dt+=ww
            if ends[j]:
                if denom>0 and dt>0:
                    accum+=dt*tp/denom
                dt=0.0
        out[b]=accum/tp if tp>0 else 0.0
    return out

EVAL = njit(cache=True)(eval_loop) if njit is not None else eval_numpy

def calc(pred,counts,g,y,w):
    pred=np.asarray(pred)
    assert pred.ndim==1 and len(pred)==len(y) and np.isfinite(pred).all()
    ix=np.argsort(-pred,kind='stable')
    s=pred[ix]
    ends=np.r_[s[1:]!=s[:-1],True]
    return EVAL(counts,g[ix],y[ix],w[ix],ends)

def setup(prepared,results):
    f=json.loads((INPUT/'bootstrap_fingerprint.json').read_text())
    test=results/'test_rows.npz'
    if digest(test)!=f['test_rows_sha256']:
        raise ValueError('Test checkpoint bytes differ from the original archive; do not merge bootstrap draws.')
    with np.load(test) as m:
        pat,groups=np.unique(m['patient'],return_inverse=True)
        y=m['y'].astype(np.bool_)
        w=m['weights'].astype(np.float64)
        g=groups.astype(np.int32)
        with np.load(prepared/'rows.npz') as rows:
            np.testing.assert_array_equal(rows['g'][m['rows']],m['patient'])
            np.testing.assert_array_equal(rows['y'][m['rows']],m['y'])
    pp=pd.read_csv(prepared/'patients.csv')
    strata=pp.loc[pat,'site'].astype(str)+'_'+pp.loc[pat,'case'].astype(str)
    rng=np.random.default_rng(f['seed'])
    counts=np.ones((f['n_resamples']+1,len(pat)),dtype=np.int16)
    for st in sorted(strata.unique()):
        ids=np.flatnonzero(strata.to_numpy()==st)
        counts[1:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=f['n_resamples']).astype(np.int16)
        assert np.all(counts[:,ids].sum(axis=1)==len(ids))
    if hashlib.sha256(counts.tobytes()).hexdigest()!=f['bootstrap_counts_sha256']:
        raise ValueError('Bootstrap resamples differ from the original run; verify the package versions and test metadata.')
    return counts,g,y,w

def summarize(scores,index,out):
    rows=[]
    def stat(label,contrast,draws,a):
        lo,hi=np.quantile(a[1:],[.025,.975])
        rows.append(dict(label=label,contrast=contrast,draws=draws,estimate=a[0],lower=lo,upper=hi,
                         bootstrap_sd=np.std(a[1:],ddof=1),fraction_positive=np.mean(a[1:]>0)))
    sizes=[25,100,400,1000]
    for e in sizes:
        for a,b in [('group','row'),('group_1se','row'),('group','fixed_hgb'),('group_1se','fixed_hgb')]:
            stat(f'{e} events',a+' minus '+b,5,np.mean([scores[e,r,a]-scores[e,r,b] for r in range(5)],axis=0))
    for e1,e2 in zip(sizes,sizes[1:]):
        for a,b in [('group','row'),('group_1se','row')]:
            stat(f'{e2} minus {e1} events',a+' minus '+b+' change',5,
                 np.mean([(scores[e2,r,a]-scores[e2,r,b])-(scores[e1,r,a]-scores[e1,r,b]) for r in range(5)],axis=0))
    result=pd.DataFrame(rows)
    result.to_csv(out/'conditional_bootstrap_summary.csv',index=False)
    index.to_csv(out/'conditional_bootstrap_index.csv',index=False)
    np.savez_compressed(out/'conditional_bootstrap_ap.npz',ap=np.stack([scores[x] for x in index[['events','rep','method']].itertuples(index=False,name=None)]))
    print(result.to_string(index=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',default='prepared')
    p.add_argument('--results',default='results_clean')
    p.add_argument('--out',default='conditional_full')
    a=p.parse_args()
    prepared,results,out=map(Path,[a.prepared,a.results,a.out])
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'cache'; cache.mkdir(exist_ok=True)
    counts,g,y,w=setup(prepared,results)
    print('Verified test checkpoint and shared bootstrap resamples; engine:',
          'numba' if njit is not None else 'numpy',flush=True)
    man=json.loads((results/'run_manifest.json').read_text())
    reference=json.loads((INPUT/'run_manifest.json').read_text())
    if man['candidates']!=reference['candidates'] or man['seed']!=reference['seed']:
        raise ValueError('Candidate grid or seed differs from the completed summary.')
    ci={c['id']:i for i,c in enumerate(man['candidates'])}
    expected=pd.read_csv(INPUT/'all_selections.csv')
    index=expected[['events','rep','method','candidate']].sort_values(['events','rep','method']).reset_index(drop=True)
    assert len(index)==100 and not index.duplicated(['events','rep','method']).any()
    prior=pd.read_csv(INPUT/'prior_bootstrap_index.csv')
    with np.load(INPUT/'prior_bootstrap_ap.npz') as z:
        ap=z['ap']
    assert ap.shape==(len(prior),len(counts)) and len(prior)==60
    lookup=expected.set_index(['events','rep','method'])
    scores={}
    for i,row in enumerate(prior.itertuples()):
        key=(row.events,row.rep,row.method)
        target=lookup.loc[key]
        assert target.candidate==row.candidate
        np.testing.assert_allclose(ap[i,0],target.test_ap,atol=2e-10,rtol=0)
        scores[key]=ap[i]
    for (e,r),rows in expected.groupby(['events','rep']):
        if all((e,r,m) in scores for m in rows.method):
            continue
        sub=results/f'rep{r:02d}_events{e:04d}'
        local=pd.read_csv(sub/'selections.csv').set_index('method')
        assert set(local.index)==set(rows.method)
        done={}
        for row in rows.itertuples():
            assert local.loc[row.method,'candidate']==row.candidate
            np.testing.assert_allclose(local.loc[row.method,'test_ap'],row.test_ap,atol=2e-10,rtol=0)
            if row.candidate not in done:
                predfile=sub/f'c{ci[row.candidate]:02d}.npz'
                h=digest(predfile)
                cp=cache/f'{e}_{r}_{ci[row.candidate]:02d}.npz'
                ap=None
                if cp.exists():
                    with np.load(cp) as ck:
                        if str(ck['prediction_sha256'])==h and str(ck['counts_sha256'])==hashlib.sha256(counts.tobytes()).hexdigest():
                            ap=ck['ap']
                if ap is None:
                    with np.load(predfile) as pred:
                        assert str(pred['candidate_id'])==row.candidate
                        ap=calc(pred['outer'],counts,g,y,w)
                    np.testing.assert_allclose(ap[0],row.test_ap,atol=2e-10,rtol=0)
                    tmp=cp.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,ap=ap,prediction_sha256=h,counts_sha256=hashlib.sha256(counts.tobytes()).hexdigest())
                    tmp.replace(cp)
                assert ap.shape==(len(counts),) and np.isfinite(ap).all()
                np.testing.assert_allclose(ap[0],row.test_ap,atol=2e-10,rtol=0)
                done[row.candidate]=ap
                print(f'{e} events, rep {r}, {row.candidate}: done',flush=True)
            scores[e,r,row.method]=done[row.candidate]
    assert len(scores)==100
    summarize(scores,index,out)
    print('Completed 20 draws; intervals are conditional on the fitted models and selection decisions.',flush=True)

if __name__=='__main__':
    main()
