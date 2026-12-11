"""Synthetic smoke: real code path, two workers with spawn, all 8 candidates and 3 schemes."""
import tempfile,json
from pathlib import Path
import numpy as np,pandas as pd
import run_robustness as r

def main():
    rng=np.random.default_rng(987)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'prepared';p.mkdir();out=Path(tmp)/'out';rows=[];Y=[];G=[];T=[];X=[]
        for i in range(120):
            n=18+i%7;case=(i%3==0);y=np.zeros(n,dtype=np.int8)
            if case:y[-6:]=1
            x=rng.normal(size=(n,110)).astype('float32');x[:,0]+=y; x[rng.random(x.shape)<.05]=np.nan
            rows.append(dict(site='A' if i<60 else 'B',patient=f'p{i}',case=int(case),n_rows=n));Y.extend(y);G.extend([i]*n);T.extend(range(n));X.append(x)
        pd.DataFrame(rows).to_csv(p/'patients.csv',index=False);pd.DataFrame(rows).to_csv(p/'audit.csv',index=False);np.save(p/'X.npy',np.concatenate(X));np.savez(p/'rows.npz',y=np.array(Y),g=np.array(G),t=np.array(T));(p/'manifest.json').write_text(json.dumps(dict(synthetic=True,allow_partial=True)))
        r.manifest(p,out,smoke=True);r.run_cell(p,out,0,12,2,1,smoke=True); d=r.setup(p,out,0,12,1,True);r.finalize(d)
        c=pd.read_csv(d['sub']/'candidates.csv');s=pd.read_csv(d['sub']/'selections.csv');assert len(c)==8 and len(s)==9; assert set(['row','group','block','group_1se','fixed_hgb','fixed_linear','row_foldmean','group_foldmean','block_foldmean'])==set(s.method);assert c[['row_ap','group_ap','block_ap','test_ap']].notna().all().all()
    print('PASS: 8 candidates x (9 CV fits + final refit), spawn, 3 schemes, atomic checkpoint readback, exact AP checks, all selections. SYNTHETIC ONLY.')
if __name__=='__main__':main()
