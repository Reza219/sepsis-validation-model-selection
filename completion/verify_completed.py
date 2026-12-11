"""Recompute metrics and selections from checkpoint predictions, without using benchmark.ap."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr

def weighted_ap(y,s,w):
    ix=np.argsort(-s,kind='stable'); y=y[ix]; s=s[ix]; w=w[ix]
    end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(w*y)[end]; total=np.cumsum(w)[end]
    if tp[-1]<=0: return 0.
    return float(np.sum(np.diff(np.r_[0.,tp])/tp[-1]*np.divide(tp,total,out=np.zeros_like(tp),where=total>0)))

def main(prepared,out):
    p=Path(prepared); out=Path(out); a=pd.read_csv(p/'patients.csv'); audit=pd.read_csv(p/'audit.csv'); man=json.loads((out/'run_manifest.json').read_text()); C=man['candidates']; ids=[c['id'] for c in C]
    r=np.load(p/'rows.npz'); y,g,t=(r[k] for k in ['y','g','t']); w=1/np.bincount(g)[g]; test=np.load(out/'test_rows.npz'); te=test['rows']; gy=g[te]; ty=y[te]; tw=w[te]
    assert len(a)==39895 and len(audit)==40336 and not audit.sha256.duplicated().any(); assert len(np.unique(gy))==len(test['test_patients'])
    np.testing.assert_array_equal(np.unique(gy),np.sort(test['test_patients'])); np.testing.assert_array_equal(test['y'],ty); np.testing.assert_allclose(test['weights'],tw)
    cases=[ix for ix in np.split(np.arange(len(gy)),np.flatnonzero(np.diff(gy))+1) if ty[ix].min()==0 and ty[ix].max()==1]; sites=a.site.to_numpy()[gy]
    allsel=[]; allcand=[]; ranks=[]; contrast=[]; count=0; nc=0; subgroups=[]
    for sub in sorted(out.glob('rep*_events*')):
        if not (sub/'selections.csv').exists(): continue
        df=pd.read_csv(sub/'candidates.csv'); s=pd.read_csv(sub/'selections.csv'); ass=np.load(sub/'assignments.npz'); dr=ass['dev_rows']; dev=ass['dev_patients']; dy=y[dr]; dw=w[dr]; dg=g[dr];
        assert np.intersect1d(gy,dg).size==0; assert np.array_equal(np.unique(dg),np.sort(dev)); assert a.case.iloc[dev].sum()==int(s.events.iloc[0]);
        for f in range(3): assert np.intersect1d(dg[ass['group']==f],dg[ass['group']!=f]).size==0
        fold=[]; outputs=[]
        for i,c in enumerate(C):
            with np.load(sub/f'c{i:02d}.npz') as pred:
                assert str(pred['candidate_id'])==ids[i] and df.candidate.iloc[i]==ids[i]
                oof=pred['oof']; outer=pred['outer']; assert np.isfinite(oof).all() and np.isfinite(outer).all()
                actual=[weighted_ap(dy,oof[0],dw),weighted_ap(dy,oof[1],dw),weighted_ap(ty,outer,tw),weighted_ap(ty,outer,np.ones(len(te))),np.mean([weighted_ap(ty[ix],outer[ix],np.ones(len(ix))) for ix in cases])]
                np.testing.assert_allclose(actual,df.loc[i,['row_ap','group_ap','test_ap','test_pooled_ap','test_within_case_ap']].to_numpy(float),rtol=0,atol=2e-10); count+=5
                fap=[weighted_ap(dy[ass['group']==f],oof[1,ass['group']==f],dw[ass['group']==f]) for f in range(3)]; np.testing.assert_allclose(fap,pred['group_fold_ap'],rtol=0,atol=2e-10); fold.append(fap); count+=3; nc+=1
                outputs.append(outer)
        ri=df.row_ap.idxmax(); gi=df.group_ap.idxmax(); si=np.flatnonzero(df.group_ap>=df.group_ap.iloc[gi]-np.std(fold[gi],ddof=1)/np.sqrt(3))[0]; picks={'row':ri,'group':gi,'group_1se':si,'fixed_linear':ids.index('LR_temporal_0'),'fixed_hgb':ids.index('HGB_temporal_3')}; best=df.test_ap.max(); rep=int(s.rep.iloc[0]); ev=int(s.events.iloc[0]);
        for method,i in picks.items():
            row=s[s.method==method].iloc[0]; assert row.candidate==ids[i]; np.testing.assert_allclose([row.test_ap,row.regret],[df.test_ap.iloc[i],best-df.test_ap.iloc[i]],atol=1e-12,rtol=0)
            for site in ('A','B'):
                ix=sites==site; subgroups.append(dict(rep=rep,events=ev,method=method,site=site,ap=weighted_ap(ty[ix],outputs[i][ix],tw[ix]),prevalence=np.average(ty[ix],weights=tw[ix])))
            row=row.to_dict(); row.update(inner_row_ap=float(df.row_ap.iloc[i]),inner_group_ap=float(df.group_ap.iloc[i]),test_pooled_ap=float(df.test_pooled_ap.iloc[i]),test_within_case_ap=float(df.test_within_case_ap.iloc[i])); allsel.append(row)
        ranks.append(dict(rep=rep,events=ev,row_spearman=spearmanr(df.row_ap,df.test_ap).statistic,group_spearman=spearmanr(df.group_ap,df.test_ap).statistic,oracle_candidate=df.candidate.iloc[df.test_ap.idxmax()],oracle_ap=best))
        df['rep']=rep; df['events']=ev; allcand.append(df)
    s=pd.DataFrame(allsel); c=pd.concat(allcand,ignore_index=True); rank=pd.DataFrame(ranks); sg=pd.DataFrame(subgroups); s.to_csv(out/'completed_selections.csv',index=False); c.to_csv(out/'completed_candidates.csv',index=False); rank.to_csv(out/'rank_diagnostics.csv',index=False); sg.to_csv(out/'site_diagnostics.csv',index=False)
    x=s.pivot(index=['rep','events'],columns='method',values='test_ap'); d=pd.DataFrame({'group_minus_row':x.group-x.row,'fixed_contrast':x.fixed_linear-x.fixed_hgb,'group_minus_fixed_linear':x.group-x.fixed_linear,'row_minus_fixed_hgb':x.row-x.fixed_hgb,'group_1se_minus_group':x.group_1se-x.group}); np.testing.assert_allclose(d.group_minus_row,d.fixed_contrast+d.group_minus_fixed_linear-d.row_minus_fixed_hgb,atol=1e-12); d.to_csv(out/'paired_contrasts.csv'); d.groupby('events').mean().to_csv(out/'paired_means.csv');
    print(f'VERIFIED: {nc} candidates, {count} AP values, {len(s)} selections, {len(d)} contrasts. No refitting audit.'); print(s.groupby(['events','method'])[['test_ap','regret','inner_row_ap','inner_group_ap','test_pooled_ap','test_within_case_ap']].mean().to_string()); print(rank.to_string(index=False)); print(sg.groupby(['site','method']).ap.mean().to_string()); print(d.mean().to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--prepared',default='prepared'); a.add_argument('--out',default='results'); args=a.parse_args(); main(args.prepared,args.out)
