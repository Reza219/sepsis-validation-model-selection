"""Exact minimax error in the binary-score two-candidate toy model."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

PI = 0.015
Q = 0.03
R_LOW = 0.20

def ap(r):
    return r * PI*r/(PI*r+(1-PI)*Q) + (1-r)*PI

def error(n, r_high, r_low=R_LOW):
    k=np.arange(n+1)
    return float(np.sum(binom.pmf(k,n,r_high) *
        (binom.sf(k,n,r_low)+0.5*binom.pmf(k,n,r_low))))

def threshold(r_high):
    lo=hi=1
    while error(hi,r_high) > .05:
        hi*=2
    while lo<hi:
        m=(lo+hi)//2
        if error(m,r_high)<=.05:
            hi=m
        else:
            lo=m+1
    assert error(lo-1,r_high)>.05>=error(lo,r_high)
    return lo

def main():
    rows=[]
    for delta in [.02,.05,.10]:
        high=R_LOW+delta
        n95=threshold(high)
        for n in [10,25,50,100,200,300,1000,n95]:
            rows.append(dict(prevalence=PI,fpr=Q,recall_low=R_LOW,recall_high=high,
                ap_low=ap(R_LOW),ap_high=ap(high),gap=ap(high)-ap(R_LOW),
                events=n,error=error(n,high),n95=n95))
    d=pd.DataFrame(rows)
    d.to_csv(Path(__file__).resolve().parent/'binary_score_resolution.csv',index=False)
    print(d[d.events==d.n95].to_string(index=False))
if __name__=='__main__':
    main()
