"""Reconstruct all diagnostic summaries from saved AP matrices and decisions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

o=Path(__file__).resolve().parent
d=pd.concat([pd.read_csv(o/f'selections_rep{r}.csv') for r in (0,1)],ignore_index=True)
ranks=[]
for fit in [0,1]:
    with np.load(o/f'scores_rep{fit}.npz') as a:
        v,e,names=a['validation'],a['evaluation'],a['candidates']
        fam=np.array([x.split('_')[0] for x in names])
        for sp in range(2):
            sub=d[(d.fit_rep==fit)&(d.split==sp)]
            for i,rec in enumerate(sub.itertuples()):
                j=np.argmax(v[sp,i])
                assert names[j]==rec.candidate
                np.testing.assert_allclose(e[sp,j],rec.eval_ap,rtol=0,atol=1e-12)
                np.testing.assert_allclose(max(e[sp])-e[sp,j],rec.regret,rtol=0,atol=1e-12)
                ranks.append(dict(fit_rep=fit,split=sp,subset_rep=rec.subset_rep,design=rec.design,cases=rec.cases,controls=rec.controls,
                    spearman=spearmanr(v[sp,i],e[sp]).statistic,
                    family_regret=max(e[sp])-max(e[sp,fam==fam[j]]),
                    configuration_regret=max(e[sp,fam==fam[j]])-e[sp,j]))
rank=pd.DataFrame(ranks)
s=d.groupby(['design','cases','controls']).agg(n=('eval_ap','size'),mean_ap=('eval_ap','mean'),regret=('regret','mean'),gain_vs_fixed=('gain','mean'),fixed=('fixed_ap','mean'),oracle=('oracle_ap','mean'),HGB=('family',lambda a:(a=='HGB').mean()),win=('gain',lambda a:(a>1e-12).mean()),tie=('gain',lambda a:(abs(a)<=1e-12).mean())).reset_index()
ss=s.merge(rank.groupby(['design','cases','controls'])[['spearman','family_regret','configuration_regret']].mean().reset_index(),on=['design','cases','controls'])
ss.to_csv(o/'summary.csv',index=False)
rank.to_csv(o/'ranking_diagnostics.csv',index=False)
d.groupby(['fit_rep','split','design','cases','controls'])[['eval_ap','regret','gain']].mean().reset_index().to_csv(o/'by_grid_split.csv',index=False)
print(ss.to_string(index=False))
