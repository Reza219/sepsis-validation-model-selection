"""Execute the frozen remaining 100/400/1000-event draws; each candidate checkpoints."""
import argparse, os, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepared',default='prepared'); p.add_argument('--out',default='results'); p.add_argument('--workers',type=int,default=2); p.add_argument('--threads',type=int,default=1); p.add_argument('--include-25',action='store_true',help='Also run any missing smallest-size draws'); a=p.parse_args()
    env=os.environ.copy(); env.update({k:str(a.threads) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    script=Path(__file__).resolve().parent/'run_resumable.py'
    for ne in ((25,100,400,1000) if a.include_25 else (100,400,1000)):
        for rep in range(5):
            cmd=[sys.executable,str(script),'--prepared',a.prepared,'--out',a.out,'--rep',str(rep),'--events',str(ne),'--workers',str(a.workers),'--threads',str(a.threads)]
            subprocess.run(cmd,check=True,env=env)
    print('All requested draws completed. Run verify_completed.py against the prepared dataset and results.')
if __name__=='__main__': main()
