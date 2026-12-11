"""Collect all cells; optionally reverify every stored prediction with independent AP."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr,t
import run_robustness as r

def main():
    a=argparse.ArgumentParser();a.add_argument('--prepared',default='prepared');a.add_argument('--out',default='robustness_v1');a.add_argument('--verify',action='store_true');args=a.parse_args();out=Path(args.out);prepared=Path(args.prepared)
    r.manifest(prepared,out)
    tables=[];sels=[];folds=[];inventory=[];files=[out/'run_manifest.json']
    for sp in r.SPLITS:
        for n in r.COUNTS:
            sub=out/f'split{sp:02d}'/f'events{n:04d}';done=sum((sub/f'c{i:02d}.npz').exists() for i in range(len(r.C)));complete=done==len(r.C) and all((sub/f).exists() for f in ('candidates.csv','selections.csv','fold_counts.csv','assignments.npz'))
            inventory.append(dict(split=sp,events=n,candidates=done,complete=complete))
            if not complete:continue
            if args.verify:r.finalize(r.setup(prepared,out,sp,n,1))
            c=pd.read_csv(sub/'candidates.csv');s=pd.read_csv(sub/'selections.csv');f=pd.read_csv(sub/'fold_counts.csv');assert c.candidate.tolist()==list(r.IDS)
            assert c.split.eq(sp).all() and c.events.eq(n).all();assert s.split.eq(sp).all() and s.events.eq(n).all()
            assert not s.method.duplicated().any()
            for row in s.itertuples():
                q=c[c.candidate==row.candidate].iloc[0]; np.testing.assert_allclose([row.test_ap,row.test_pooled_ap,row.test_within_case_ap],[q.test_ap,q.test_pooled_ap,q.test_within_case_ap],atol=1e-12,rtol=0)
                np.testing.assert_allclose(row.regret,row.family_regret+row.config_regret,atol=1e-12,rtol=0)
            for method in ['row','group']+(['block'] if sp in r.BLOCK_SPLITS and n in (400,1000) else []):
                assert s.loc[s.method==method,'candidate'].iloc[0]==c.loc[c[method+'_ap'].idxmax(),'candidate']
            tables.append(c);sels.append(s);folds.append(f);files += [sub/'assignments.npz',sub.parent/'test.npz']
    inv=pd.DataFrame(inventory);r.csv_save(inv,out/'inventory.csv');files.append(out/'inventory.csv');print(inv.to_string(index=False)); print(f"Complete {int(inv.complete.sum())}/60 cells")
    if not tables:raise SystemExit('No complete cells')
    c=pd.concat(tables,ignore_index=True);s=pd.concat(sels,ignore_index=True);f=pd.concat(folds,ignore_index=True);summary=s.groupby(['events','method']).agg(draws=('split','size'),test_ap=('test_ap','mean'),pooled_ap=('test_pooled_ap','mean'),within_case_ap=('test_within_case_ap','mean'),regret=('regret','mean'),family_regret=('family_regret','mean'),config_regret=('config_regret','mean')).reset_index()
    pairs=[];ranks=[]
    for (sp,n),g in s.groupby(['split','events']):
        q=g.set_index('method');c0=c[(c.split==sp)&(c.events==n)]
        for a,b in [('group','row'),('group_1se','row'),('group','fixed_hgb'),('group_1se','fixed_hgb'),('row_foldmean','row'),('group_foldmean','group'),('block','row'),('group','block')]:
            if a not in q.index or b not in q.index:continue
            for metric in ['test_ap','test_pooled_ap','test_within_case_ap']:
                pairs.append(dict(split=sp,events=n,contrast=a+' minus '+b,metric=metric,difference=q.loc[a,metric]-q.loc[b,metric]))
        for a in ['row','group','block']:
            if a+'_ap' in c0 and c0[a+'_ap'].notna().all():ranks.append(dict(split=sp,events=n,scheme=a,spearman=spearmanr(c0[a+'_ap'],c0.test_ap).statistic))
    p=pd.DataFrame(pairs); ps=p.groupby(['events','contrast','metric']).difference.agg(['size','mean','std','min','max']).reset_index();ps['wins']=p.groupby(['events','contrast','metric']).difference.apply(lambda x:int((x>0).sum())).to_numpy();ps['split_MC_se']=ps['std']/np.sqrt(ps['size']);ps['split_MC_lo']=ps['mean']-t.ppf(.975,ps['size']-1)*ps['split_MC_se'];ps['split_MC_hi']=ps['mean']+t.ppf(.975,ps['size']-1)*ps['split_MC_se']
    # These intervals quantify Monte Carlo variability over random splits of this finite dataset, NOT population confidence intervals.
    changes=[]
    for (contrast,metric),g in p.groupby(['contrast','metric']):
        h=g.pivot(index='split',columns='events',values='difference')
        for lo,hi in zip(r.COUNTS[:-1],r.COUNTS[1:]):
            if lo not in h or hi not in h:continue
            for split,v in (h[hi]-h[lo]).dropna().items():changes.append(dict(split=split,contrast=contrast,metric=metric,from_events=lo,to_events=hi,change=v))
    ch=pd.DataFrame(changes,columns=['split','contrast','metric','from_events','to_events','change']); cp=out/'paired_changes.csv';r.csv_save(ch,cp);files.append(cp)
    # Check nested membership within each split and quantify between-split overlaps.
    rosters={}; overlap=[]
    for sp in r.SPLITS:
        prev=None
        for n in r.COUNTS:
            sub=out/f'split{sp:02d}'/f'events{n:04d}'
            if not (sub/'assignments.npz').exists():continue
            with np.load(sub/'assignments.npz') as a:dev=a['stays']
            with np.load(sub.parent/'test.npz') as a:te=a['stays']
            assert not np.intersect1d(dev,te).size
            if prev is not None:assert np.isin(prev,dev).all(), 'Development samples not nested'
            prev=dev;rosters[sp,n]=(dev,te)
    patients=pd.read_csv(prepared/'patients.csv');case=patients.case.to_numpy().astype(bool)
    for n in r.COUNTS:
        avail=[sp for sp in r.SPLITS if (sp,n) in rosters]
        for j,sp in enumerate(avail):
            for sp2 in avail[j+1:]:
                a,b=rosters[sp,n];c1,d=rosters[sp2,n];inter=np.intersect1d(a,c1);test_inter=np.intersect1d(b,d)
                overlap.append(dict(events=n,split_a=sp,split_b=sp2,shared_development_stays=len(inter),shared_development_cases=int(case[inter].sum()),shared_test_stays=len(test_inter),shared_test_cases=int(case[test_inter].sum())))
    op=out/'overlap.csv';r.csv_save(pd.DataFrame(overlap,columns=['events','split_a','split_b','shared_development_stays','shared_development_cases','shared_test_stays','shared_test_cases']),op);files.append(op)
    for name,df in [('all_candidates',c),('all_selections',s),('all_fold_counts',f),('summary',summary),('paired',p),('paired_summary',ps),('rankings',pd.DataFrame(ranks))]:
        path=out/(name+'.csv');r.csv_save(df,path);files.append(path)
    dst=Path('Sepsis_robustness_summary.zip')
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(files)):z.write(path,path.relative_to(out).as_posix())
    print(f'{dst}: {dst.stat().st_size:,} bytes; predictions retained locally. Full audit requested: {args.verify}')
    if not inv.complete.all():print('WARNING: partial results; do not treat as completed protocol.')
if __name__=='__main__':main()
