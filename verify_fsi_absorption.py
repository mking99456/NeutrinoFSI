#!/usr/bin/env python3
"""Compare full-statistics Stage 2 absorption counts against existing caches.
No ROOT reads. Legacy p/n/d cuts are total particle KE, matching Stage 2.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import fsi_plots as fp
import fsi_definitions as fd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='fsi_production_v1');p.add_argument('--legacy',default='inclusive_topology_threshold_scan');p.add_argument('--model',nargs='+',choices=fd.ACTIVE_MODELS,default=fd.ACTIVE_MODELS);p.add_argument('--energy',nargs='+',type=int,choices=fd.ENERGIES,default=fd.ENERGIES);args=p.parse_args()
    samples=fp.load_samples(args.source,args.model,args.energy)
    if not samples:raise ValueError('No Stage 2 caches')
    bad=0
    for (m,e),s in samples.items():
        meta,_=s;raw=meta['fate_counts'].get('5',0);new=fp.channel_n(meta,'absorption');joint=meta['joint'].get('5,0',0)
        ok=raw==new==joint
        print(f'{m} {e}: fate 5={raw:,}; zero pi={new:,}; overlap={joint:,} | '+('MATCH' if ok else 'MISMATCH'))
        bad+=not ok
        path=Path(args.legacy)/f'{m}_{e}.json'
        if not path.is_file():print('  No legacy topology cache');continue
        legacy=json.loads(path.read_text());sig=legacy['signature'];current=meta['signature']['input']
        if any(sig[k]!=current[k] for k in ('version','files','generated','absorption')):print('  Legacy provenance differs; comparison skipped');bad+=1;continue
        for t in sorted(set(meta['thresholds'])&set(map(int,legacy['counts']))):
            a=Counter()
            for key,v in fp.topology(s,'absorption',t).items():a[key[:3]]+=v
            b=Counter({tuple(map(int,k.split(','))):v for k,v in legacy['counts'][str(t)].items()})
            diff=sum(abs(a[k]-b[k]) for k in set(a)|set(b));print(f'  Cut {t} MeV: L1 count difference {diff:,}');bad+=bool(diff)
    if bad:raise SystemExit(f'{bad} mismatches; investigate before using results')
if __name__=='__main__':main()
