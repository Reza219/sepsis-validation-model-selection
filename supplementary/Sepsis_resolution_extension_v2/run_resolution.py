"""No model fits. Fixed-grid AP subset selection and finite-population linearization."""
from pathlib import Path
import argparse, json, io, zipfile, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr
try:
    from numba import njit
except ImportError:
    njit=None
HERE=Path(__file__).resolve().parent
REF=HERE/'reference'

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def get_npz(z,name):
    return np.load(io.BytesIO(z.read(name)),allow_pickle=False)

def setup(results=None,prepared=None,archives=None):
    if archives is not None:
        z=zipfile.ZipFile(archives/'Sepsis_validation_400event_first_v1.zip')
        t=get_npz(z,'results/test_rows.npz'); m=json.loads(z.read('results/run_manifest.json'))
        patients=pd.read_csv(REF/'input/patients.csv'); z.close()
    else:
        t=np.load(results/'test_rows.npz',allow_pickle=False)
        m=json.loads((results/'run_manifest.json').read_text())
        patients=pd.read_csv(prepared/'patients.csv')
        expected=pd.read_csv(REF/'input/patients.csv')
        pd.testing.assert_frame_equal(patients,expected)
        with np.load(prepared/'rows.npz') as rows:
            np.testing.assert_array_equal(rows['g'][t['rows']],t['patient'])
            np.testing.assert_array_equal(rows['y'][t['rows']],t['y'])
    with t:
        pat,g=np.unique(t['patient'],return_inverse=True); y=t['y'].astype(bool); w=t['weights'].astype(float)
        h=hashlib.sha256()
        for key in ['rows','patient','y','t','weights','test_patients','reservoir']:
            h.update(np.ascontiguousarray(t[key]).tobytes())
        assert h.hexdigest()==(REF/'test_arrays_sha256.txt').read_text().strip()
    assert len(pat)==9974
    np.testing.assert_allclose(np.bincount(g,weights=w),1,atol=1e-12,rtol=0)
    df=patients.iloc[pat]; case=df.case.to_numpy(); site=df.site.to_numpy()
    assert case.sum()==622
    strata=[np.flatnonzero((site==s)&(case==c)) for c in [0,1] for s in ['A','B']]
    with np.load(REF/'split_design.npz') as d:
        np.testing.assert_array_equal(pat,d['patients'])
        valid=d['validation_membership']; counts=d['counts']; cells=d['designs']
    assert m['candidates']==json.loads((REF/'candidates.json').read_text())
    return pat,g,y,w,strata,valid,counts,cells,m['candidates']

def ap_loop(counts,g,y,w,ends):
    a=np.empty(len(counts))
    for i in range(len(counts)):
        tp=0.; total=0.; dt=0.; area=0.
        for j in range(len(g)):
            v=counts[i,g[j]]
            if v!=0.:
                weight=v*w[j]; total+=weight
                if y[j]: tp+=weight; dt+=weight
            if ends[j]:
                if dt>0.: area+=dt*tp/total; dt=0.
        a[i]=area/tp if tp>0 else 0.
    return a

def ap_numpy(counts,g,y,w,ends):
    ii=np.flatnonzero(ends); out=np.empty(len(counts))
    for j,c in enumerate(counts):
        ww=w*c[g]; p=np.cumsum(ww*y)[ii]; n=np.cumsum(ww)[ii]
        out[j]=np.sum(np.diff(p,prepend=0.)*np.divide(p,n,out=np.zeros_like(p),where=n>0))/p[-1] if p[-1]>0 else 0.
    return out
AP=njit(cache=True)(ap_loop) if njit is not None else ap_numpy

def calc(pred,counts,g,y,w):
    ix=np.argsort(-pred,kind='stable'); s=pred[ix]
    return AP(counts,g[ix],y[ix],w[ix],np.r_[s[1:]!=s[:-1],True])

def influence(pred,g,y,w,N):
    """Derivative wrt patient multiplicative weight at all weights =1."""
    ix=np.argsort(-pred,kind='stable'); s=pred[ix]; yy=y[ix]; ww=w[ix]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    mass=np.add.reduceat(ww,starts); pos=np.add.reduceat(ww*yy,starts)
    total=np.cumsum(mass); tp=np.cumsum(pos); prec=tp/total; P=tp[-1]
    ap=np.dot(pos,prec)/P
    suffix1=np.cumsum((pos/total)[::-1])[::-1]
    suffix2=np.cumsum((pos*prec/total)[::-1])[::-1]
    lens=np.diff(np.r_[starts,len(s)])
    d=ww*(yy*np.repeat(prec-ap+suffix1,lens)-np.repeat(suffix2,lens))/P
    grad=np.bincount(g[ix],weights=d,minlength=N)
    assert abs(grad.sum())<1e-10
    return ap,grad

def run(out,events,rep,results=None,prepared=None,archives=None,reference_scores=False):
    pat,g,y,w,strata,valid,counts,cells,cs=setup(results,prepared,archives)
    ids=np.array([c['id'] for c in cs]); fam=np.array([c['family'] for c in cs]); base=list(ids).index('HGB_temporal_3')
    name=f'e{events:04d}_r{rep:02d}'
    out.mkdir(parents=True,exist_ok=True)
    fp=out/f'{name}.npz'
    if fp.exists():
        raise FileExistsError(f'{fp} exists; remove explicitly to recompute')
    old=None
    if reference_scores:
        old=np.load(REF/f'scores_rep{rep}.npz')
        assert np.array_equal(old['candidates'],ids)
    mu=np.zeros((2,40)); grads=np.zeros((2,len(pat),40))
    select=np.zeros((2,384,40)); evaluation=np.zeros((2,40)); checks=[]
    source=None
    if archives:
        assert events==400 and rep in [0,1]
        source=zipfile.ZipFile(archives/('Sepsis_validation_400event_first_v1.zip' if rep==0 else 'Sepsis_validation_400event_second_v2.zip'))
    for j,c in enumerate(ids):
        f=f'rep{rep:02d}_events{events:04d}/c{j:02d}.npz'
        p=get_npz(source,'results/'+f) if source else np.load(results/f,allow_pickle=False)
        with p:
            assert str(p['candidate_id'])==c; pred=p['outer']
        assert pred.shape==y.shape and np.isfinite(pred).all()
        for s in range(2):
            mask=valid[s,g]; pp=pred[mask]; gg=g[mask]; yy=y[mask]; ww=w[mask]
            mu[s,j],grads[s,:,j]=influence(pp,gg,yy,ww,len(pat))
            evaluation[s,j]=average_precision_score(y[~mask],pred[~mask],sample_weight=w[~mask])
            if old is None:
                select[s,:,j]=calc(pp,counts[s],gg,yy,ww)
            else:
                select[s,:,j]=old['validation'][s,:,j]
                np.testing.assert_allclose(evaluation[s,j],old['evaluation'][s,j],atol=1e-10,rtol=0)
            if j in [0,15,29,39]:
                np.testing.assert_allclose(mu[s,j],average_precision_score(yy,pp,sample_weight=ww),atol=1e-10,rtol=0)
                for i in [0,5,6,11,127,383]:
                    wt=ww*counts[s,i,gg]; ok=wt>0
                    expect=average_precision_score(yy[ok],pp[ok],sample_weight=wt[ok])
                    # Also exercise local exact AP code when reusing the reference matrix.
                    actual=calc(pp,counts[s,i:i+1],gg,yy,ww)[0]
                    np.testing.assert_allclose([actual,select[s,i,j]],[expect,expect],atol=1e-10,rtol=0)
                for st in strata:
                    k=int(st[valid[s,st]][0])
                    h=1e-3; indicator=(gg==k)
                    a=average_precision_score(yy,pp,sample_weight=ww*(1+h*indicator))
                    b=average_precision_score(yy,pp,sample_weight=ww*(1-h*indicator))
                    fd=(a-b)/(2*h); error=abs(fd-grads[s,k,j])
                    assert error<2e-9
                    checks.append(dict(events=events,rep=rep,split=s,candidate=c,patient=k,analytic=grads[s,k,j],finite_difference=fd,abs_error=error))
        if (j+1)%10==0: print(f'{name}: {j+1}/40 candidates',flush=True)
    if old is not None: old.close()
    if source is not None: source.close()
    # Save arrays atomically; all future summaries can be rebuilt without the prediction files.
    temp=fp.with_suffix('.tmp.npz')
    np.savez_compressed(temp,validation=select,evaluation=evaluation,mu=mu,grad=grads,candidates=ids)
    temp.replace(fp)
    pd.DataFrame(checks).to_csv(out/f'{name}_derivative_checks.csv',index=False)
    print(f'{name}: completed; {len(checks)} derivative checks',flush=True)

def summarize(out):
    # No original predictions required. Reconstruct strata from stored design and patient roster.
    with np.load(REF/'split_design.npz') as d:
        pat=d['patients']; valid=d['validation_membership']; counts=d['counts']; cells=d['designs']
    df=pd.read_csv(REF/'input/patients.csv').iloc[pat]
    strata=[np.flatnonzero((df.site.to_numpy()==s)&(df.case.to_numpy()==c)) for c in [0,1] for s in ['A','B']]
    rows=[]; selections=[]; pairs=[]
    rng=np.random.default_rng(601210)
    for fp in sorted(out.glob('e[0-9][0-9][0-9][0-9]_r[0-9][0-9].npz')):
        events=int(fp.stem[1:5]); rep=int(fp.stem[7:9])
        with np.load(fp) as a:
            v,e,mu,grad,ids=[a[k] for k in ['validation','evaluation','mu','grad','candidates']]
        base=list(ids).index('HGB_temporal_3')
        for s in range(2):
            best=int(np.argmax(mu[s])); oracle=int(np.argmax(e[s]))
            for j,(design,k,nneg) in enumerate(cells):
                sub=v[s,j::len(cells)]; draws=counts[s,j::len(cells)]
                covs=[]
                for st in strata:
                    pool=st[valid[s,st]]
                    ns=np.count_nonzero(draws[:,pool],axis=1); assert np.all(ns==ns[0])
                    G=grad[s,pool,:]
                    covs.append(len(pool)**2*(1/ns[0]-1/len(pool))*np.cov(G,rowvar=False,ddof=1))
                cov=sum(covs); eig,U=np.linalg.eigh(cov)
                assert eig.min()>-1e-10
                normal=mu[s]+rng.standard_normal((10000,len(ids)))@(U*np.sqrt(np.maximum(eig,0))).T
                chosen=np.argmax(sub,axis=1); gauss=np.argmax(normal,axis=1)
                # Variance contribution for all distinct unordered candidate contrasts
                x,z=np.triu_indices(len(ids),1)
                def dv(C): return np.maximum(0,np.diag(C)[x]+np.diag(C)[z]-2*C[x,z])
                pv=dv(cov); cv=dv(covs[0]+covs[1]); ev=np.var(sub[:,x]-sub[:,z],axis=0,ddof=1)
                ok=pv>1e-14
                rows.append(dict(events=events,rep=rep,split=s,design=design,cases=int(k),controls=int(nneg),
                    empirical_regret=np.mean(e[s,oracle]-e[s,chosen]),gaussian_regret=np.mean(e[s,oracle]-e[s,gauss]),
                    empirical_gain=np.mean(e[s,chosen]-e[s,base]),gaussian_gain=np.mean(e[s,gauss]-e[s,base]),
                    empirical_rank=np.mean([spearmanr(a,e[s]).statistic for a in sub]),
                    case_share=(pv.sum()-cv.sum())/pv.sum(),predicted_sd_rms=np.sqrt(pv.mean()),
                    empirical_sd_rms=np.sqrt(ev.mean()),sd_ratio=np.sqrt(ev.mean()/pv.mean()),
                    mean_ap_bias=np.mean(sub-mu[s]),fixed=e[s,base],oracle=e[s,oracle]))
                for a,sel in enumerate(chosen):
                    selections.append(dict(events=events,rep=rep,split=s,design=design,cases=int(k),controls=int(nneg),subset=a,candidate=ids[sel],eval_ap=e[s,sel],regret=e[s,oracle]-e[s,sel]))
                for alt in np.argsort(-mu[s])[:5]:
                    if alt==best: continue
                    d=sub[:,best]-sub[:,alt]
                    vec=np.eye(len(ids))[best]-np.eye(len(ids))[alt]
                    var=vec@cov@vec; var_case=vec@(covs[2]+covs[3])@vec
                    pairs.append(dict(events=events,rep=rep,split=s,design=design,cases=int(k),controls=int(nneg),best=ids[best],alternative=ids[alt],
                        full_gap=mu[s,best]-mu[s,alt],empirical_mean=d.mean(),empirical_sd=d.std(ddof=1),
                        predicted_sd=np.sqrt(max(var,0)),case_share=var_case/var if var>0 else np.nan))
    d=pd.DataFrame(rows)
    d.to_csv(out/'diagnostic_cells.csv',index=False)
    d.groupby(['events','design','cases','controls']).mean(numeric_only=True).drop(columns=['rep','split']).reset_index().to_csv(out/'resolution_summary.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selection_records.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'top_pair_diagnostics.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',type=Path,default=Path('prepared'))
    p.add_argument('--results',type=Path,default=Path('results_clean'))
    p.add_argument('--out',type=Path,default=Path('resolution_full'))
    p.add_argument('--events',type=int,default=1000,choices=[400,1000])
    p.add_argument('--reps',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--archives',type=Path)
    p.add_argument('--reference-scores',action='store_true')
    p.add_argument('--summarize-only',action='store_true')
    a=p.parse_args()
    if not a.summarize_only:
        for rep in a.reps:
            if (a.out/f'e{a.events:04d}_r{rep:02d}.npz').exists():
                print(f'{a.events}/{rep}: existing complete grid; skipping')
                continue
            run(a.out,a.events,rep,a.results,a.prepared,a.archives,a.reference_scores)
    summarize(a.out)
