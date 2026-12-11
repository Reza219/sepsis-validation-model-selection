"""Read original PSV files from combined ZIP or directory; no extraction needed."""
import argparse, csv, hashlib, io, json, re, zipfile
from pathlib import Path, PurePosixPath
import numpy as np

SIGNALS = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp','WBC','Lactate','Creatinine','Platelets','Bilirubin_total','BUN']
HEADER = 'HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets Age Gender Unit1 Unit2 HospAdmTime ICULOS SepsisLabel'.split()
CORE = SIGNALS + ['Age','Gender','log_ICULOS']
FEATURES = CORE + [s+'_missing' for s in CORE] + [f'{s}_{stat}_{w}h' for w in (6,24) for stat in ('mean','sd','count') for s in SIGNALS]
EXPECTED = {'A':20336,'B':20000}


def parse(raw):
    lines = raw.decode('utf-8-sig').splitlines()
    if not lines or lines[0].split('|') != HEADER:
        raise ValueError('unexpected PSV header')
    a = np.loadtxt(io.StringIO('\n'.join(lines[1:])),delimiter='|',ndmin=2)
    if a.ndim != 2 or a.shape[1] != len(HEADER) or not len(a):
        raise ValueError('invalid shape')
    return a


def label(a):
    """Return indices, binary labels, audit info. T is a row index, not ICULOS."""
    n=len(a); clock=a[:,-2]; lab=a[:,-1]; case=bool(np.any(lab==1))
    d={'n_raw':n,'raw_case':int(case),'first_positive':-1,'onset_index':-1,'status':'retained'}
    def reject(reason):
        d['status']=reason; return np.empty(0,int),np.empty(0,np.uint8),d
    if not np.all(np.isfinite(clock)) or np.any(clock<1) or np.any(clock!=np.floor(clock)) or np.any(np.diff(clock)!=1):
        return reject('invalid_clock')
    if not np.all(np.isin(lab,[0,1])) or np.any(np.diff(lab)<0):
        return reject('invalid_label')
    if case:
        f=int(np.flatnonzero(lab==1)[0]); T=f+6
        d.update(first_positive=f,onset_index=T)
        if f==0: return reject('left_truncated_label')
        if T>=n: return reject('onset_not_observed')
        ix=np.arange(T); y=(ix>=f).astype(np.uint8)
    else:
        ix=np.arange(max(0,n-6)); y=np.zeros(len(ix),np.uint8)
        if not len(ix): return reject('insufficient_followup')
    return ix,y,d


def features(a):
    vals=a[:,[HEADER.index(s) for s in SIGNALS]].copy()
    vals[~np.isfinite(vals)]=np.nan
    base=np.column_stack((vals,a[:,HEADER.index('Age')],a[:,HEADER.index('Gender')],np.log1p(a[:,-2])))
    base[~np.isfinite(base)]=np.nan
    n=len(a); z=np.nan_to_num(vals,nan=0.0); mask=np.isfinite(vals)
    # Sufficient statistics use only current and preceding samples.
    def cumulative(x): return np.vstack((np.zeros((1,x.shape[1])),np.cumsum(x,axis=0,dtype=np.float64)))
    count,ss,ss2=map(cumulative,(mask,z,z*z)); parts=[base,(~np.isfinite(base)).astype(float)]
    for w in (6,24):
        end=np.arange(1,n+1); start=np.maximum(0,end-w)
        c=count[end]-count[start]; s=ss[end]-ss[start]; s2=ss2[end]-ss2[start]
        mean=np.divide(s,c,out=np.full_like(s,np.nan),where=c>0)
        v=np.maximum(0,np.divide(s2,c,out=np.full_like(s2,np.nan),where=c>0)-mean*mean)
        sd=np.where(c>=2,np.sqrt(v),np.nan)
        parts.extend((mean,sd,c))
    return np.concatenate(parts,axis=1).astype(np.float32)


def site_of(name):
    m=re.search(r'(?:^|/)training_set([AB])(?:/|$)',name.replace('\\','/'),re.I)
    if not m: raise ValueError('PSV not located in a training_setA/B directory: '+name)
    return m.group(1).upper()


def records(source):
    p=Path(source)
    if p.is_dir():
        for path in sorted(p.rglob('*.psv')):
            name=path.relative_to(p).as_posix(); yield site_of(name),path.stem,path.read_bytes()
    elif zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith('.psv') and '__MACOSX' not in name and not PurePosixPath(name).name.startswith('._'):
                    yield site_of(name),PurePosixPath(name).stem,z.read(name)
    else: raise ValueError('Input must be a ZIP or directory containing training_setA and training_setB')


def prepare(source,out,allow_partial=False,synthetic=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise FileExistsError('Refusing to overwrite prepared manifest')
    counts={'A':0,'B':0}; seen=set(); xs=[]; ys=[]; gs=[]; times=[]; audit=[]; kept=[]; hashes={}
    for site,pid,raw in records(source):
        key=site+':'+pid
        if key in seen: raise ValueError('duplicate ID: '+key)
        seen.add(key); counts[site]+=1
        digest=hashlib.sha256(raw).hexdigest(); hashes[key]=digest
        a=parse(raw); ix,y,d=label(a); d.update(site=site,patient=pid,sha256=digest,n_eligible=len(ix),n_positive=int(y.sum()))
        audit.append(d)
        if not len(ix): continue
        g=len(kept); kept.append(dict(site=site,patient=pid,case=int(y.any()),n_rows=len(ix)))
        xs.append(features(a)[ix]); ys.append(y); gs.append(np.full(len(ix),g,np.int32)); times.append(a[ix,-2].astype(np.int32))
    if not allow_partial and counts!=EXPECTED: raise ValueError(f'Incomplete dataset: {counts}, expected {EXPECTED}')
    if not xs: raise ValueError('No eligible records')
    X=np.concatenate(xs); y=np.concatenate(ys); g=np.concatenate(gs); t=np.concatenate(times)
    np.save(out/'X.npy',X); np.savez(out/'rows.npz',y=y,g=g,t=t)
    for name,rows in [('audit.csv',audit),('patients.csv',kept)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out/'manifest.json').open('w') as f: json.dump(dict(raw_counts=counts,retained=len(kept),n_rows=len(y),positive_hours=int(y.sum()),n_cases=int(sum(p['case'] for p in kept)),feature_names=FEATURES,compact_dim=2*len(CORE),synthetic=synthetic,allow_partial=allow_partial,source=str(source)),f,indent=2)
    print((out/'manifest.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--out',default='prepared'); p.add_argument('--allow-partial',action='store_true',help='inventory or smoke test only'); a=p.parse_args(); prepare(a.source,a.out,a.allow_partial)
