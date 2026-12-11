from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parents[1]; d=p/'data/robustness'
s=pd.read_csv(d/'all_selections.csv'); pairs=pd.read_csv(d/'paired.csv'); f=pd.read_csv(d/'all_fold_counts.csv')
n=[25,100,400,1000]; sp=[0,3,6,9,12]
mean=s.groupby(['events','method']).mean(numeric_only=True)
with (p/'robustness_tables.tex').open('w') as out:
 def macro(name,rows): out.write('\\newcommand{\\'+name+'}{%\n'+'\n'.join(rows)+'%\n}\n')
 methods=[('row','Row CV'),('group','Stay-disjoint CV'),('group_1se','Stay-disjoint one-SE'),('fixed_hgb','Fixed HGB'),('fixed_linear','Fixed LR')]
 macro('RobustLearningRows',[l+' & '+' & '.join(f'{mean.loc[(i,m),"test_ap"]:.5f}' for i in n)+r' \\' for m,l in methods])
 rows=[]
 for i in n:
  a=pairs[(pairs.events==i)&(pairs.contrast=='group minus row')&(pairs.metric=='test_ap')].difference
  rows.append(f'{i:,} & {a.mean():+.5f} & {a.std():.5f} & [{a.min():+.5f}, {a.max():+.5f}] & {(a>0).sum()}/15 '+r'\\')
 macro('RobustContrastRows',rows)
 rows=[]
 for m,l in [('test_ap','Stay-balanced AP'),('test_pooled_ap','Row-pooled AP'),('test_within_case_ap','Within-case AP')]:
  for b,lab in [('row','row CV'),('fixed_hgb','fixed HGB')]:
   a=pairs[(pairs.contrast=='group minus '+b)&(pairs.metric==m)]
   rows.append(l+' vs. '+lab+' & '+' & '.join(f'{a.loc[a.events==i,"difference"].mean():+.5f}' for i in n)+r' \\')
 macro('RobustMetricRows',rows)
 rows=[]
 for m,l in [('row','Row CV'),('block','Contiguous-block CV'),('group','Stay-disjoint CV')]:
  r=s[s.split.isin(sp)&s.method.eq(m)].groupby('events').test_ap.mean(); q=f[f.split.isin(sp)&f.scheme.eq(m)].groupby('events').shared_positive_stays.mean()
  rows.append(l+f' & {r[400]:.5f} & {r[1000]:.5f} & {q[400]:.1f} & {q[1000]:.1f} '+r'\\')
 macro('RobustBlockRows',rows)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':8.5})
fig,ax=plt.subplots(figsize=(6.4,3.5)); colors=['#b35806','#2166ac','#555555']
for m,l,col in [('row','Row CV',colors[0]),('group','Stay-disjoint CV',colors[1]),('fixed_hgb','Fixed HGB',colors[2])]:
 ax.plot(n,[mean.loc[(i,m),'test_ap'] for i in n],color=col,marker='o',label=l,linestyle='--' if m=='fixed_hgb' else '-')
ax.set_xscale('log');ax.set_xticks(n,labels=['25','100','400','1,000']);ax.set_xlabel('Development event-positive stays');ax.set_ylabel('Mean held-out stay-balanced AP');ax.set_ylim(.018,.069);ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left');fig.tight_layout();fig.savefig(p/'figures/robustness_learning.png',dpi=240);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.4,3.4)); q=pairs[(pairs.contrast=='group minus row')&pairs.metric.eq('test_ap')].pivot(index='split',columns='events',values='difference')
for _,r in q.iterrows():ax.plot(n,r.values,color='#a0a0a0',alpha=.65,linewidth=.9,marker='.',markersize=3)
ax.plot(n,q.mean().values,color='#2166ac',linewidth=2.4,marker='o',label='Mean across 15 splits');ax.axhline(0,color='black',linewidth=.8);ax.axhline(.02,color='#b35806',linestyle='--',linewidth=1,label='Benchmark target (0.02)');ax.set_xscale('log');ax.set_xticks(n,labels=['25','100','400','1,000']);ax.set_xlabel('Development event-positive stays');ax.set_ylabel('Stay-disjoint minus row AP');ax.legend(loc='upper left');fig.tight_layout();fig.savefig(p/'figures/robustness_contrasts.png',dpi=240);plt.close(fig)
print('Generated four robustness table macros and two figures.')
