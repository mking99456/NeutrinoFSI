#!/usr/bin/env python3
"""Targeted follow-up to Stage 1. Read its exact ranges.csv; no production changes.
Requires the existing analysis.py, fsi_definitions.py, fsi_validation.py,
NumPy, Awkward and Uproot. Output CSVs and PNGs; no notebook or ROOT GUI.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

M_PI = 139.57039
M_PI0 = 134.9768
# Diagnostic tolerances, not interaction definitions.
DE_TOL = 0.1  # MeV
COS_TOL = 1e-6
P_TOL = 0.1   # MeV/c
M_GG_WINDOW = 5.0  # MeV/c^2
HIST_EDGES = {
    'delta_ke_MeV': np.linspace(-400, 400, 801),
    'angle_deg': np.linspace(0,180,361),
    'recoil_p_MeV_c': np.linspace(0,1000,501),
    'momentum_balance_MeV_c': np.linspace(0,1000,501),
    'gamma_pair_mass_MeV': np.linspace(0,400,401),
    'pion_energy_excess_MeV': np.linspace(-400,400,801),
}


def hist_update(hist, key, values):
    values = np.asarray(values, dtype=float)
    edges = HIST_EDGES[key[-1]]
    good = np.isfinite(values)
    hist[key]['counts'] += np.histogram(values[good], bins=edges)[0]
    hist[key]['under'] += int(np.sum(good & (values < edges[0])))
    hist[key]['over'] += int(np.sum(good & (values > edges[-1])))
    hist[key]['nonfinite'] += int(np.sum(~good))


def bucket():
    return {'counts': None, 'under':0, 'over':0, 'nonfinite':0}


def process(a, counts, hist):
    import awkward as ak
    import analysis as ana
    from fsi_validation import _trim
    p,e = ana.particles(a)
    px,py,pz = (_trim(a,k,ak)*1000. for k in ('pxh','pyh','pzh'))
    fate = ak.to_numpy(a['probe_fsi'])
    incoming = ak.to_numpy(a['ke'])*1000.
    count = ana.count
    A,Z,ion = ana.nuclear(p)
    pip = p == 211
    pion = pip | (p == 111) | (p == -211)
    ar = p == 1000180400
    baryon = (p==2212)|(p==2112)|(ion & (A<=4))
    npi = count(pion)
    single = (npi == 1) & (count(pip)==1)
    intact = single & (count(ar)==1) & (ak.to_numpy(a['nh'])==2)
    light = count(baryon)>0
    # Exclusive diagnostic populations within the two stored fates.
    groups = {
        'fate1_single_plus': single & (fate==1),
        'fate4_pi_plus_Ar40_only': intact & (fate==4),
        'fate4_light_baryon': single & (fate==4) & light,
        'fate4_other_no_light_baryon': single & (fate==4) & ~light & ~intact,
    }
    pin = np.sqrt(incoming*(incoming+2*M_PI))
    sums = lambda v,m: ak.to_numpy(ak.sum(v[m],axis=1))
    tx,ty,tz = (sums(v,pip) for v in (px,py,pz))
    pp = np.sqrt(tx*tx+ty*ty+tz*tz)
    cos = np.divide(tz,pp,out=np.full(pp.shape,np.nan),where=pp>0)
    delta = sums(e-M_PI,pip)-incoming
    angle = np.degrees(np.arccos(np.clip(cos,-1,1)))
    rx,ry,rz = (sums(v,ar) for v in (px,py,pz))
    recoil = np.sqrt(rx*rx+ry*ry+rz*rz)
    balance = np.sqrt((tx+rx)**2+(ty+ry)**2+(tz+rz-pin)**2)
    unchanged = (np.abs(delta)<=DE_TOL) & ((1-cos)<=COS_TOL) & (np.sqrt(tx*tx+ty*ty+(tz-pin)**2)<=P_TOL)
    def add(group, observable, v):
        k=(group,observable)
        if k not in hist:
            hist[k]=bucket(); hist[k]['counts']=np.zeros(len(HIST_EDGES[observable])-1,dtype=np.int64)
        hist_update(hist,k,v)
    counts['all','events'] += len(a)
    for name,mask in groups.items():
        counts[name,'events'] += int(mask.sum())
        counts[name,'pion_unchanged_within_tolerances'] += int(np.sum(mask & unchanged))
        counts[name,'pion_deflected_or_energy_changed'] += int(np.sum(mask & ~unchanged & np.isfinite(delta) & np.isfinite(cos)))
        counts[name,'invalid_pion_kinematics'] += int(np.sum(mask & ~(np.isfinite(delta)&np.isfinite(cos))))
        add(name,'delta_ke_MeV',delta[mask]); add(name,'angle_deg',angle[mask])
    g='fate4_pi_plus_Ar40_only'; mask=groups[g]
    counts[g,'unchanged_and_recoil_le_0p1'] += int(np.sum(mask & unchanged & (recoil<=P_TOL)))
    counts[g,'changed_and_recoil_gt_0p1'] += int(np.sum(mask & ~unchanged & (recoil>P_TOL) & np.isfinite(cos) & np.isfinite(delta)))
    counts[g,'momentum_balance_le_0p1'] += int(np.sum(mask & (balance<=P_TOL)))
    add(g,'recoil_p_MeV_c',recoil[mask]); add(g,'momentum_balance_MeV_c',balance[mask])
    # Photon-pair diagnostics in zero-pion events. No automatic pi0 reconstruction.
    g='zero_recorded_pion'; z=npi==0
    counts[g,'events'] += int(z.sum())
    gm=p[z]==22
    ng=count(gm)
    counts[g,'at_least_two_photons'] += int(np.sum(ng>=2))
    gam=ak.zip({'e':e[z][gm],'px':px[z][gm],'py':py[z][gm],'pz':pz[z][gm]})
    pair=ak.combinations(gam,2,fields=['a','b'])
    m2=(pair.a.e+pair.b.e)**2-(pair.a.px+pair.b.px)**2-(pair.a.py+pair.b.py)**2-(pair.a.pz+pair.b.pz)**2
    mass=np.sqrt(ak.where(m2>=0,m2,ak.where(m2>-1e-4,0.,np.nan)))
    counts[g,'photon_pairs'] += int(ak.sum(ak.num(mass,axis=1)))
    counts[g,'events_with_pi0_mass_pair'] += int(ak.sum(ak.any(np.abs(mass-M_PI0)<=M_GG_WINDOW,axis=1)))
    counts[g,'events_with_photon_pair_energy_ge_pi0_mass'] += int(ak.sum(ak.any((pair.a.e+pair.b.e)>=M_PI0,axis=1)))
    add(g,'gamma_pair_mass_MeV',ak.to_numpy(ak.flatten(mass)))
    # A positive excess is not by itself a full event energy-conservation test.
    g='multiple_recorded_pions'; mask=npi>=2
    excess=sums(e,pion)-incoming-M_PI
    counts[g,'events'] += int(mask.sum())
    counts[g,'pion_energy_exceeds_incident_by_gt_1MeV'] += int(np.sum(mask & (excess>1)))
    add(g,'pion_energy_excess_MeV',excess[mask])


def write_csv(path, header, rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ranges',default='plots/fsi_validation_v1/ranges.csv')
    ap.add_argument('--out',default='plots/fsi_followup')
    ap.add_argument('--model',nargs='+'); ap.add_argument('--energy',type=int,nargs='+')
    ap.add_argument('--step',default='32 MB'); args=ap.parse_args()
    import uproot
    import analysis as ana
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ranges=defaultdict(list)
    with open(args.ranges,newline='') as f:
        for r in csv.DictReader(f):
            key=(r['model'],int(r['energy']))
            if args.model and key[0] not in args.model: continue
            if args.energy and key[1] not in args.energy: continue
            ranges[key].append((r['file'],int(r['start']),int(r['stop']),int(r['file_entries'])))
    if not ranges: ap.error('No matching entry ranges')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    branches=list(ana.BRANCHES)+['ke','pxh','pyh','pzh']
    rows=[]; hrows=[]
    for (m,en),rr in sorted(ranges.items()):
        counts=Counter(); hist={}
        expected=0
        for filename,lo,hi,nentries in rr:
            if not 0<=lo<hi<=nentries: raise ValueError(f'Invalid range: {filename}')
            expected+=hi-lo
            with uproot.open(filename) as f:
                t=ana.checked_tree(f)
                if t.num_entries!=nentries: raise ValueError(f'Changed input: {filename}')
                for a in t.iterate(branches,entry_start=lo,entry_stop=hi,step_size=args.step,library='ak'):
                    process(a,counts,hist)
        if counts['all','events']!=expected: raise ValueError('Entry count mismatch')
        for (g,k),n in sorted(counts.items()): rows.append((m,en,g,k,n))
        for (g,k),h in sorted(hist.items()):
            edges=HIST_EDGES[k]
            hrows.extend((m,en,g,k,lo,hi,int(n),'in_range') for lo,hi,n in zip(edges[:-1],edges[1:],h['counts']))
            hrows.extend((m,en,g,k,'','',h[s],s) for s in ('under','over','nonfinite'))
        print(f'{m} {en} MeV: {expected:,} events',flush=True)
        # One figure per sample: show the raw diagnostic spectra, not a fate reclassification.
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        for ax,k in zip(axes.flat,HIST_EDGES):
            for (g,obs),h in hist.items():
                if obs!=k or h['counts'].sum()==0: continue
                ax.stairs(h['counts'],HIST_EDGES[k],label=g)
            ax.set(title=k,ylabel='Entries',yscale='symlog')
            if ax.has_data(): ax.legend(fontsize=6)
        fig.suptitle(f'{m} | {en} MeV | diagnostic counts')
        fig.tight_layout(); fig.savefig(out/f'{m}_{en}.png',dpi=140); plt.close(fig)
    write_csv(out/'followup_counts.csv',['model','energy','population','diagnostic','count'],rows)
    write_csv(out/'followup_histograms.csv',['model','energy','population','observable','bin_low','bin_high','count','status'],hrows)
    print(f'Saved to {out}')

if __name__=='__main__': main()
