"""Run independent sample jobs, recording wall times and exit status. No shared output paths between jobs."""
import argparse, csv, itertools, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from analysis import MODELS, ENERGIES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--model',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--energy',nargs='+',type=int,choices=ENERGIES,default=ENERGIES)
    p.add_argument('--max-files',type=int)
    p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.jobs<1 or (a.max_files is not None and a.max_files<1): p.error('positive jobs/max-files required')
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    jobs=list(itertools.product(dict.fromkeys(a.model),dict.fromkeys(a.energy)))
    script=Path(__file__).with_name('analysis.py').resolve()
    def run(job):
        m,e=job; t=time.monotonic(); log=out/f'{m}_{e}.log'
        cmd=[sys.executable,'-u',str(script),'--model',m,'--energy',str(e),'--out',str(out),'--seed',str(a.seed)]
        if a.max_files is not None: cmd+=['--max-files',str(a.max_files)]
        with log.open('w') as f: rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
        manifests=list(out.glob(f'{m}_{e}*_process_manifest.csv'))
        rows=[]
        if len(manifests)==1:
            with manifests[0].open() as f: rows=list(csv.DictReader(f))
        good=[r for r in rows if r['status']=='ok']; n=sum(int(r['entries']) for r in good)
        elapsed=time.monotonic()-t
        status='failed' if rc else ('no_data' if not good else ('partial' if len(good)!=len(rows) else 'ok'))
        row=dict(model=m,energy=e,seconds=round(elapsed,3),attempted=len(rows),good=len(good),events=n,events_per_second=round(n/elapsed,1),status=status,returncode=rc)
        print(row,flush=True); return row
    start=time.monotonic()
    with (out/'timing.csv').open('w',newline='') as f, ThreadPoolExecutor(max_workers=a.jobs) as pool:
        fields=['model','energy','seconds','attempted','good','events','events_per_second','status','returncode']; writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); f.flush()
        from concurrent.futures import as_completed
        for future in as_completed([pool.submit(run,j) for j in jobs]): writer.writerow(future.result()); f.flush()
    elapsed=time.monotonic()-start
    (out/'wall_seconds.txt').write_text(str(elapsed)+'\n')
    print(f'Total wall time: {elapsed:.1f} s',flush=True)
if __name__=='__main__': main()
