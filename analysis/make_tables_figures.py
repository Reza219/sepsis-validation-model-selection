from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parents[1]; data=p/'data'; fig=p/'figures'; fig.mkdir(exist_ok=True)
c=pd.read_csv(data/'all_candidates.csv');s=pd.read_csv(data/'all_selections.csv'); assert len(c)==800 and len(s)==100
n=[25,100,400,1000]; methods=['row','group','group_1se','fixed_hgb','fixed_linear']; labels=['Row CV','Stay-disjoint CV','Stay-disjoint one-SE','Fixed HGB','Fixed LR']; lc=s.groupby(['events','method']).mean(numeric_only=True); oracle=c.groupby(['events','rep']).test_ap.max().groupby('events').mean()
for row in s.itertuples():
 q=c[(c.events==row.events)&(c.rep==row.rep)&(c.candidate==row.candidate)].iloc[0]; np.testing.assert_allclose([row.test_ap,row.test_pooled_ap,row.test_within_case_ap],[q.test_ap,q.test_pooled_ap,q.test_within_case_ap],atol=1e-12,rtol=0)
# For the paper: calculate all table rows rather than transcribe.
with (p/'tables_generated.tex').open('w') as f:
 def macro(name,lines): f.write('\\newcommand{\\'+name+'}{%\n'+'\n'.join(lines)+'%\n}\n')
 macro('LearningRows',[l+' & '+' & '.join(f'{lc.loc[(i,m),"test_ap"]:.5f}' for i in n)+r' \\' for m,l in zip(methods,labels)]+['Best in grid (retrospective) & '+' & '.join(f'{oracle[i]:.5f}' for i in n)+r' \\'])
 b=pd.read_csv(data/'conditional_bootstrap_summary.csv'); rows=[]
 for i in n:
  r=b[(b.label==f'{i} events')&(b.contrast=='group minus row')].iloc[0]; dif=s[s.events==i].pivot(index='rep',columns='method',values='test_ap'); wins=int((dif.group>dif.row).sum()); rows.append(f'{i:,} & {r.estimate:+.5f} & [{r.lower:+.5f}, {r.upper:+.5f}] & {wins}/5 '+r'\\')
 macro('BootstrapRows',rows)
 fr=pd.read_csv(data/'family_regret.csv').groupby(['events','method'])[['family_regret','config_regret']].mean(); macro('RegretRows',[f'{i:,} & '+' & '.join(f'{fr.loc[(i,m),k]:.5f}' for m in ['row','group'] for k in ['family_regret','config_regret'])+r' \\' for i in n]);
 macro('MetricRows',[label+' & '+' & '.join(f'{lc.loc[(i,"group"),metric]-lc.loc[(i,"fixed_hgb"),metric]:+.5f}' for i in n)+r' \\' for label,metric in [('Stay-balanced AP','test_ap'),('Row-pooled AP','test_pooled_ap'),('Within-case AP','test_within_case_ap')]])
 a=pd.read_csv(data/'resolution_400.csv');d=pd.read_csv(data/'resolution_1000.csv'); a=a[a.design=='fixed_controls'].set_index('cases');d=d[d.design=='fixed_controls'].set_index('cases'); macro('ResolutionRows',[f'{i} & {a.loc[i,"empirical_regret"]:.5f} & {d.loc[i,"empirical_regret"]:.5f} & {a.loc[i,"empirical_gain"]:+.5f} & {d.loc[i,"empirical_gain"]:+.5f} '+r'\\' for i in a.index])
# Use a restrained, readable research figure style.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180,'axes.labelsize':10,'legend.fontsize':8.5,'savefig.bbox':'tight'})
colors=['#b35806','#2166ac','#4393c3','#555555','#999999']; markers=['s','o','^','D','v']
fig1,ax=plt.subplots(figsize=(6.4,3.6));
for m,l,col,mark in zip(methods,labels,colors,markers):ax.plot(n,[lc.loc[(i,m),'test_ap'] for i in n],label=l,marker=mark,color=col,linestyle='--' if m.startswith('fixed') else '-',linewidth=1.7,markersize=5)
ax.plot(n,oracle.values,color='#222222',linestyle=':',label='Best in grid (retrospective)');ax.set_xscale('log');ax.set_xticks(n,labels=['25','100','400','1,000']);ax.set_xlabel('Development event-positive stays');ax.set_ylabel('Held-out stay-balanced AP');ax.set_ylim(.015,.068);ax.grid(axis='y',alpha=.23);ax.legend(ncol=2,loc='upper left');fig1.savefig(fig/'learning_curve.png',dpi=240);plt.close(fig1)
fig2,ax=plt.subplots(figsize=(6.4,3.35));
for n0,file,col,mark in [(400,'resolution_400.csv','#2166ac','o'),(1000,'resolution_1000.csv','#b35806','s')]:
 q=pd.read_csv(data/file);q=q[q.design=='fixed_controls'];ax.plot(q.cases,q.empirical_regret,color=col,marker=mark,linewidth=1.8,label=f'{n0:,} training events: observed');ax.plot(q.cases,q.gaussian_regret,color=col,linestyle='--',linewidth=1.5,label=f'{n0:,} training events: Gaussian')
ax.set_xlabel('Validation event-positive stays');ax.set_ylabel('Held-out best-in-grid AP gap');ax.set_xticks([10,50,100,200,300]);ax.set_ylim(0,.015);ax.grid(axis='y',alpha=.23);ax.legend(loc='upper right');fig2.savefig(fig/'resolution.png',dpi=240);plt.close(fig2)
print('Verified',len(c),'candidate records and',len(s),'selection-to-candidate matches. Generated tables and figures.')
