"""Retrospective original-grid replay, not independent evidence."""
from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[1]; c=pd.read_csv(root/'data/all_candidates.csv');ids=['LR_temporal_0','LR_temporal_4','HGB_temporal_0','HGB_temporal_3','RF_temporal_0','RF_temporal_4','ET_temporal_0','ET_temporal_4']; rows=[]
for (n,r),g in c.groupby(['events','rep']):
    h=g[g.candidate.isin(ids)].set_index('candidate').loc[ids]; assert len(h)==8
    for m,k in [('row',h.row_ap.idxmax()),('group',h.group_ap.idxmax()),('fixed_hgb','HGB_temporal_3'),('fixed_linear','LR_temporal_0')]:
        x=h.loc[k];rows.append(dict(events=n,rep=r,method=m,candidate=k,test_ap=x.test_ap,test_pooled_ap=x.test_pooled_ap,test_within_case_ap=x.test_within_case_ap,regret=h.test_ap.max()-x.test_ap))
a=pd.DataFrame(rows);a.to_csv(root/'data/reduced_grid_replay.csv',index=False);s=a.groupby(['events','method'])[['test_ap','test_pooled_ap','test_within_case_ap','regret']].mean().reset_index();s.to_csv(root/'data/reduced_grid_replay_summary.csv',index=False);print(s.to_string(index=False))
