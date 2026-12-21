#!/usr/bin/env python3
"""Batch plots and manifest, ordered by channel -> type -> observable -> KE -> cut."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import fsi_definitions as fd
import fsi_analysis as fa
import fsi_plots as fp

DEFAULT_CHANNELS=('absorption','scattering_combined','scatter_light','scatter_other','elastic_like','cex','dcex','pion_production')
DEFAULT_OBS=('lead_pion_ke','lead_pion_p','lead_pion_costh','lead_pion_pt','sublead_pion_ke','tot_pion_ke','tot_pion_E','pion_ke_loss','pion_E_excess','lead_p_ke','lead_n_ke','tot_p_ke','tot_n_ke','tot_pn_ke','tot_cluster_ke','tot_baryon_ke','visible_baryon_ke','tot_had_ke')


def write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='fsi_production_v1');p.add_argument('--out',default='plots/fsi_v1')
    p.add_argument('--model',nargs='+',choices=fd.ACTIVE_MODELS,default=fd.ACTIVE_MODELS)
    p.add_argument('--energy',nargs='+',type=int,choices=fd.ENERGIES,default=fd.ENERGIES)
    p.add_argument('--channel',nargs='+',choices=(*fa.PHYSICS_CHANNELS,'scattering_combined'),default=DEFAULT_CHANNELS)
    p.add_argument('--threshold',nargs='+',type=int,default=fa.THRESHOLDS)
    p.add_argument('--obs',nargs='+',choices=tuple(fa.OBS),default=DEFAULT_OBS)
    p.add_argument('--kind',nargs='+',choices=('rates','kinematics_1d','kinematics_2d','topologies','multiplicities','pn_correlation'),default=('rates','kinematics_1d','kinematics_2d','topologies','multiplicities','pn_correlation'))
    p.add_argument('--normalization',choices=('shape','per_channel','per_generated','counts','mb'),default='per_channel')
    p.add_argument('--provisional-scales',action='store_true');p.add_argument('--allow-partial',action='store_true');p.add_argument('--allow-missing',action='store_true');p.add_argument('--all-observables',action='store_true');p.add_argument('--kinematic-thresholds',action='store_true',help='Also plot thresholded baryon KE distributions')
    args=p.parse_args()
    if args.normalization=='mb' and not args.provisional_scales:p.error('mb requires --provisional-scales')
    samples=fp.load_samples(args.source,args.model,args.energy,args.allow_partial)
    if not samples:raise SystemExit('No caches loaded')
    if not args.allow_missing and len(samples)!=len(set(args.model))*len(set(args.energy)):raise SystemExit('Missing requested caches; use --allow-missing intentionally')
    ts=sorted(set(args.threshold)); es=sorted(set(args.energy));out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    for meta,_ in samples.values():
        if not set(ts)<=set(meta['thresholds']):raise ValueError('Requested threshold absent from caches')
    manifest=[];flows=[];rates=[];joint=[];flags=[]
    def record(path,c,kind,obs='',e=0,t=0):
        if path.exists():manifest.append(dict(channel=c,kind=kind,observable=obs,energy=e,threshold=t,path=str(path.relative_to(out))))
    for (m,e),(meta,_) in samples.items():
        for c in (*fa.CHANNELS,'scattering_combined'):
            n=fp.channel_n(meta,c);rates.append(dict(model=m,energy=e,channel=c,count=n,generated=meta['n_generated'],fraction=n/meta['n_generated']))
        for k,n in meta['joint'].items():
            f,c=map(int,k.split(','));joint.append(dict(model=m,energy=e,fate=f,channel=fa.CHANNELS[c],count=n))
        for c,d in meta['flags'].items():flags.append(dict(model=m,energy=e,channel=c,**d))
    write(out/'channel_rates.csv',rates);write(out/'fate_vs_channel.csv',joint);write(out/'quality_flags.csv',flags)
    if 'rates' in args.kind:
        path=out/'rates.pdf';fp.plot_rates(samples,path=path);record(path,'overview','rates')
        if args.provisional_scales:
            path=out/'provisional_cross_sections.pdf';fp.plot_rates(samples,path=path,mode='mb',channels=('absorption','cex','dcex','pion_production','scattering_combined','scatter_light','scatter_other','elastic_like'));record(path,'overview','rates','provisional_mb')
    for c in args.channel:
        print(f'Plotting {c}',flush=True)
        # Remove stale files for a particular requested plot before generation; empty channels never reuse old plots.
        def location(kind,obs,e,t):
            path=out/c/kind/obs/f'KE_{e}MeV'/f'thr_{t}MeV.pdf'
            if path.exists():path.unlink()
            if path.with_suffix('.csv').exists():path.with_suffix('.csv').unlink()
            return path
        if 'kinematics_1d' in args.kind:
            for obs in (fa.OBS if args.all_observables else args.obs):
                if c=='absorption' and ('pion' in obs or any(f'_{s}_' in obs for s in fa.PIONS)):continue
                eligible=obs.endswith('_ke') and not obs.startswith(('particle_','lead_pi','tot_pi')) and obs!='sublead_pion_ke'
                cuts=ts if args.kinematic_thresholds and eligible else [0]
                for e in es:
                    for t in cuts:
                        path=location('kinematics_1d',obs,e,t)
                        rows=fp.plot_1d(samples,c,e,obs,t,mode=args.normalization,path=path)
                        flows.extend(dict(channel=c,energy=e,threshold=t,observable=obs,**r) for r in rows)
                        record(path,c,'kinematics_1d',obs,e,t)
        if 'kinematics_2d' in args.kind:
            for obs in fa.PAIRS:
                for e in es:
                    path=location('kinematics_2d',obs,e,0);fp.plot_2d(samples,c,e,obs,path=path);record(path,c,'kinematics_2d',obs,e,0)
        if 'topologies' in args.kind:
            orders={t:fp.global_order(samples,c,t) for t in ts}
            for e in es:
                for t in ts:
                    path=location('topologies','exclusive',e,t);fp.plot_topologies(samples,c,e,t,orders[t],path=path);record(path,c,'topologies','exclusive',e,t)
        for kind,func in [('multiplicities',fp.plot_multiplicities),('pn_correlation',fp.plot_pn)]:
            if kind not in args.kind:continue
            for e in es:
                for t in ts:
                    path=location(kind,kind,e,t);func(samples,c,e,t,path=path);record(path,c,kind,kind,e,t)
    write(out/'histogram_flow.csv',flows)
    (out/'plot_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Saved {len(manifest)} figures to {out}',flush=True)

if __name__=='__main__':main()
