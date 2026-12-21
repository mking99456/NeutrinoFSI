#!/usr/bin/env python3
"""Stage 2: all-channel pi+ Ar kinematics and topologies, one streaming ROOT pass.
Run beside analysis.py, inclusive_topologies.py and the stage-1 modules.
"""
import argparse, json, os, tempfile, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import fsi_definitions as fd

VERSION=1
CHANNELS=('absorption','cex','dcex','pion_production','no_interaction_like',
          'scatter_light','scatter_other','elastic_like','single_plus_unresolved')
PHYSICS_CHANNELS=tuple(c for c in CHANNELS if c!='no_interaction_like')
COMBINED=('scatter_light','scatter_other','elastic_like')
SPECIES=tuple(fd.SPECIES)
BARYONS=SPECIES[:6]
PIONS=SPECIES[6:]
THRESHOLDS=fd.BARYON_THRESHOLDS
# MeV, MeV/c, dimensionless; full stored ranges, explicit histogram flow.
KE=np.arange(0.,3000.1,5.); P=np.arange(0.,3000.1,5.)
COS=np.linspace(-1.,1.,101); SIGNED=np.arange(-3000.,3000.1,5.)
MULT=np.arange(-.5,40.6,1.)
OBS={}
for s in SPECIES:
    for name,edges in [('ke',KE),('p',P),('pt',P),('costh',COS)]:
        OBS[f'particle_{s}_{name}']=edges
        OBS[f'lead_{s}_{name}']=edges
    OBS[f'tot_{s}_ke']=KE
OBS.update(tot_pn_ke=KE,tot_cluster_ke=KE,tot_baryon_ke=KE,visible_baryon_ke=KE,
           tot_pion_ke=KE,tot_pion_E=KE,tot_had_ke=KE,lead_pion_ke=KE,
           sublead_pion_ke=KE,lead_pion_p=P,lead_pion_pt=P,lead_pion_costh=COS,
           pion_ke_loss=SIGNED,pion_E_excess=SIGNED,lead_pion_delta_ke=SIGNED)
# 2D coarser axes limit storage; explicit joint-flow diagnostics.
K2=np.arange(0.,3000.1,20.); S2=np.arange(-3000.,3000.1,20.)
PAIRS={
 'pion_ke_vs_costh':('lead_pion_ke','lead_pion_costh',K2,np.linspace(-1,1,51)),
 'pion_ke_vs_baryon_ke':('lead_pion_ke','tot_baryon_ke',K2,K2),
 'pion_loss_vs_proton_ke':('pion_ke_loss','tot_p_ke',S2,K2),
 'proton_ke_vs_neutron_ke':('tot_p_ke','tot_n_ke',K2,K2),
 'lead_vs_sublead_pion_ke':('lead_pion_ke','sublead_pion_ke',K2,K2),
 'proton_mult_vs_pion_ke':('np','lead_pion_ke',MULT,K2),
}


def sum_event(ids,v,n):
    return np.bincount(ids,weights=v,minlength=n)


def counts_event(ids,n):
    return np.bincount(ids,minlength=n)


def leading_indices(ids,ke,n):
    """One index per event, highest KE; ties resolved by first particle."""
    best=np.full(n,-np.inf); np.maximum.at(best,ids,ke)
    cand=np.flatnonzero(ke==best[ids]); idx=np.full(n,len(ids),dtype=np.int64)
    np.minimum.at(idx,ids[cand],cand)
    return idx


def classify(ids,pdg,e,px,py,pz,incoming,fate):
    """Common exclusive channel assignment; independent of baryon cuts.
    Requires exact recorded pi+ only or pi+ Ar40 for no-interaction-like.
    A changed intact two-body state with recoil and balance is elastic-like,
    not a definitive microscopic elastic label. Unchanged nontrivial or
    invalid single-plus events remain unresolved rather than forced to scatter.
    """
    n=len(incoming); counts=lambda m:counts_event(ids[m],n)
    A=(pdg//10)%1000; Z=(pdg//10000)%1000
    ion=(pdg>=1000000000)&(pdg<1100000000)&(A>=2)&(Z<=A)
    light=(pdg==2212)|(pdg==2112)|(ion&(A<=4))
    pip=pdg==211; ar=pdg==1000180400
    pion=fd.pion_channel(counts(pip),counts(pdg==111),counts(pdg==-211))
    one=pion==1; nh=counts_event(ids,n); intact=one&(counts(ar)==1)&(nh==2)
    nb=counts(light); pin=np.sqrt(incoming*(incoming+2*fd.MASS[211]))
    tx,ty,tz=(sum_event(ids[pip],v[pip],n) for v in (px,py,pz))
    mom=np.sqrt(tx**2+ty**2+tz**2)
    cos=np.divide(tz,mom,out=np.full(n,np.nan),where=mom>0)
    delta=sum_event(ids[pip],e[pip]-fd.MASS[211],n)-incoming
    rx,ry,rz=(sum_event(ids[ar],v[ar],n) for v in (px,py,pz))
    recoil=np.sqrt(rx**2+ry**2+rz**2)
    balance=np.sqrt((tx+rx)**2+(ty+ry)**2+(tz+rz-pin)**2)
    good=np.isfinite(delta)&np.isfinite(cos)&np.isfinite(pin)
    unchanged=good&(np.abs(delta)<=.1)&((1-cos)<=1e-6)&(np.sqrt(tx**2+ty**2+(tz-pin)**2)<=.1)
    no=one&unchanged&((nh==1)|(intact&(recoil<=.1)&(balance<=.1)))
    changed=one&good&~unchanged
    elastic=changed&intact&(recoil>.1)&(balance<=.1)
    # Do not assign incompatible intact two-body states to ordinary scattering.
    scatter=changed&~intact
    ch=np.full(n,8,dtype=np.int8)
    for pc,cc in [(0,0),(2,1),(3,2),(4,3)]:ch[pion==pc]=cc
    ch[no]=4; ch[scatter&(nb>0)]=5; ch[scatter&(nb==0)]=6; ch[elastic]=7
    return ch,light,ion&(A>4)


def encode(c):
    return {','.join(map(str,k)) if isinstance(k,tuple) else str(k):int(v) for k,v in sorted(c.items())}


def accumulate_counter(c,cols):
    u,v=np.unique(np.column_stack(cols),axis=0,return_counts=True)
    c.update({tuple(map(int,k)):int(n) for k,n in zip(u,v)})


class Accumulator:
    def __init__(self,thresholds=THRESHOLDS):
        self.thresholds=tuple(thresholds); self.n=0
        self.fates=Counter(); self.channels=Counter(); self.joint=Counter()
        self.pdgs=defaultdict(Counter); self.topologies=defaultdict(Counter)
        self.h={}; self.flow={}; self.flags=defaultdict(Counter)
    def histogram(self,key,v,edges):
        if key not in self.h:self.h[key]=np.zeros(len(edges)-1,dtype=np.int64); self.flow[key]=Counter()
        f=self.flow[key]; good=np.isfinite(v); vv=v[good]
        f.update(entries=len(v),nonfinite=int((~good).sum()),under=int((vv<edges[0]).sum()),over=int((vv>edges[-1]).sum()))
        self.h[key]+=np.histogram(vv,edges)[0]
    def histogram2(self,key,x,y,xe,ye):
        if key not in self.h:self.h[key]=np.zeros((len(xe)-1,len(ye)-1),dtype=np.int64); self.flow[key]=Counter()
        good=np.isfinite(x)&np.isfinite(y); xx=x[good]; yy=y[good]
        outside=(xx<xe[0])|(xx>xe[-1])|(yy<ye[0])|(yy>ye[-1])
        self.flow[key].update(entries=len(x),nonfinite=int((~good).sum()),outside=int(outside.sum()))
        self.h[key]+=np.histogram2d(xx,yy,bins=(xe,ye))[0].astype(np.int64)
    def update(self,ids,pdg,e,px,py,pz,incoming,fate):
        n=len(incoming); self.n+=n
        if not np.all(np.isfinite(incoming)&(incoming>=0)):raise ValueError('Invalid incoming KE')
        ch,light,heavy=classify(ids,pdg,e,px,py,pz,incoming,fate)
        fv,fn=np.unique(fate,return_counts=True); self.fates.update({int(v):int(k) for v,k in zip(fv,fn)})
        cv,cn=np.unique(ch,return_counts=True); self.channels.update({CHANNELS[int(v)]:int(k) for v,k in zip(cv,cn)})
        accumulate_counter(self.joint,[fate,ch])
        # Drop the huge unscattered population from kinematics, but retain counts.
        for i,name in enumerate(CHANNELS):
            selected=np.flatnonzero(ch==i)
            if not len(selected) or name=='no_interaction_like':continue
            mask=ch[ids]==i; remap=np.full(n,-1,dtype=np.int64); remap[selected]=np.arange(len(selected))
            self.update_channel(name,remap[ids[mask]],pdg[mask],e[mask],px[mask],py[mask],pz[mask],incoming[selected],light[mask],heavy[mask])
    def update_channel(self,name,ids,pdg,e,px,py,pz,incoming,light,heavy):
        n=len(incoming); pv,pn=np.unique(pdg,return_counts=True); self.pdgs[name].update({int(v):int(k) for v,k in zip(pv,pn)})
        pp=np.sqrt(px**2+py**2+pz**2); pt=np.sqrt(px**2+py**2)
        cos=np.divide(pz,pp,out=np.full(len(pp),np.nan),where=pp>0)
        mass=np.full(len(pdg),np.nan)
        for code,m in fd.MASS.items():mass[pdg==code]=m
        ke=e-mass; known=np.isfinite(mass); pion=np.isin(pdg,[211,111,-211]); baryon=known&~pion
        f=self.flags[name]; f.update(unknown_light_particles=int((light&~known).sum()),
          nonfinite_known_kinematics=int((known&~(np.isfinite(ke)&np.isfinite(pp))).sum()),
          negative_ke_lt_minus_0p1=int((known&(ke<-.1)).sum()),
          mass_shell_gt_1MeV=int((known&(np.abs(e-np.sqrt(pp**2+mass**2))>1)).sum()))
        # Keep exact truth particle counts at zero. Positive cuts are per-particle KE.
        # Numerical negatives not clamped; tracked by flow. Bad leading KE stays undefined.
        for t in self.thresholds:
            passing=(ke>t) if t else np.ones(len(pdg),dtype=bool)
            cut={s:(pdg==fd.SPECIES[s]) & (passing if s in BARYONS else True) for s in SPECIES}
            mult={s:counts_event(ids[m],n) for s,m in cut.items()}
            accumulate_counter(self.topologies[(name,t)],[mult[s] for s in SPECIES])
            # Threshold scan for event-level KE/leading KE; angles, inclusive particle
            # spectra and correlations are truth-level only, avoiding duplicate work.
            vals={}; energies={}
            for s,m in cut.items():
                si=ids[m]; sk=ke[m]; energies[s]=sum_event(si,sk,n)
                idx=leading_indices(si,sk,n); valid=idx<len(si)
                def lead(v):
                    out=np.full(n,np.nan); out[valid]=v[idx[valid]]; return out
                vals[f'tot_{s}_ke']=energies[s]; vals[f'lead_{s}_ke']=lead(sk)
                if t==0:
                    for obs,v in [('ke',ke),('p',pp),('pt',pt),('costh',cos)]:
                        self.histogram(f'{name}|0|particle_{s}_{obs}',v[m],OBS[f'particle_{s}_{obs}'])
                        if obs!='ke':vals[f'lead_{s}_{obs}']=lead(v[m])
            # Known baryons only: unmodelled light species separately flagged.
            vals.update(tot_pn_ke=energies['p']+energies['n'],
                tot_cluster_ke=sum(energies[s] for s in BARYONS[2:]),
                tot_baryon_ke=sum(energies[s] for s in BARYONS),
                visible_baryon_ke=sum(energies[s] for s in BARYONS if s!='n'),
                tot_pion_ke=sum(energies[s] for s in PIONS))
            vals['tot_had_ke']=vals['tot_baryon_ke']+vals['tot_pion_ke']
            if t==0:
                si=ids[pion]; sk=ke[pion]; idx=leading_indices(si,sk,n); valid=idx<len(si)
                for obs,v in [('ke',ke),('p',pp),('pt',pt),('costh',cos)]:
                    out=np.full(n,np.nan); out[valid]=v[pion][idx[valid]]; vals['lead_pion_'+obs]=out
                rest=np.ones(len(si),dtype=bool); rest[idx[valid]]=False
                ii=leading_indices(si[rest],sk[rest],n); ok=ii<rest.sum(); sub=np.full(n,np.nan); sub[ok]=sk[rest][ii[ok]]
                vals['sublead_pion_ke']=sub
                vals['tot_pion_E']=sum_event(si,e[pion],n)
                vals['pion_E_excess']=vals['tot_pion_E']-incoming-fd.MASS[211]
                vals['pion_ke_loss']=incoming-vals['tot_pion_ke']
                vals['lead_pion_delta_ke']=vals['lead_pion_ke']-incoming
                f['pion_energy_excess_gt_1MeV']+=int((vals['pion_E_excess']>1).sum())
                vals['np']=mult['p']
                for obs,(x,y,xe,ye) in PAIRS.items():
                    self.histogram2(f'{name}|0|2d_{obs}',vals[x],vals[y],xe,ye)
            for obs,v in vals.items():
                if obs=='np':continue
                # Pion-only distributions identical at all baryon thresholds.
                if t and (obs.startswith(('lead_pi','tot_pi','lead_pim','tot_pim'))):continue
                self.histogram(f'{name}|{t}|{obs}',v,OBS[obs])
    def validate(self):
        if sum(self.fates.values())!=self.n or sum(self.channels.values())!=self.n or sum(self.joint.values())!=self.n:raise ValueError('Event counts do not close')
        for c in PHYSICS_CHANNELS:
            for t in self.thresholds:
                if sum(self.topologies.get((c,t),{}).values())!=self.channels[c]:raise ValueError(f'Topology closure {c} {t}')
        for k,h in self.h.items():
            f=self.flow[k]
            if int(h.sum())+sum(f[x] for x in ('nonfinite','under','over','outside'))!=f['entries']:raise ValueError(f'Histogram closure {k}')
    def metadata(self):
        return dict(n_generated=self.n,fate_counts=encode(self.fates),channels=dict(self.channels),joint=encode(self.joint),
                    topologies={f'{c}|{t}':encode(v) for (c,t),v in self.topologies.items()},
                    pdgs={c:encode(v) for c,v in self.pdgs.items()},flags={c:dict(v) for c,v in self.flags.items()},flow={k:dict(v) for k,v in self.flow.items()})


def scan(meta,out,thresholds,step,max_events,force):
    import awkward as ak
    import uproot
    import analysis as ana
    from fsi_validation import _trim
    from inclusive_topologies import cache_signature
    signature={'version':VERSION,'input':cache_signature(meta,thresholds),'max_events':max_events,'fate_counts':meta['fate_counts']}
    model,energy=meta['model'],meta['energy']; dest=Path(out)/f'{model}_{energy}.npz'
    if dest.exists() and not force:
        with np.load(dest,allow_pickle=False) as z: old=json.loads(z['metadata'].item())
        if old['signature']==signature:print(f'CACHED {dest}',flush=True);return
        raise ValueError(f'Stale cache {dest}; use a new output directory or --force')
    acc=Accumulator(thresholds); start=last=time.monotonic(); target=min(max_events or meta['n_generated'],meta['n_generated'])
    branches=ana.BRANCHES+['ke','pxh','pyh','pzh']
    for path in meta['files']:
        if acc.n>=target:break
        with uproot.open(path) as f:
            tree=ana.checked_tree(f); stop=min(tree.num_entries,target-acc.n)
            for a in tree.iterate(branches,entry_stop=stop,step_size=step,library='ak'):
                pdg,e=ana.particles(a); nh=ak.to_numpy(a['nh']); ids=np.repeat(np.arange(len(a)),nh)
                flat=lambda v:ak.to_numpy(ak.flatten(v,axis=1))
                incoming=ak.to_numpy(a['ke'])*1000.
                if np.any(np.abs(incoming-energy)>.1):raise ValueError(f'Incoming KE differs from nominal {energy}: {path}')
                acc.update(ids,flat(pdg),flat(e),*(flat(_trim(a,k,ak))*1000. for k in ('pxh','pyh','pzh')),incoming,ak.to_numpy(a['probe_fsi']))
                now=time.monotonic()
                if now-last>=20:print(f'{model} {energy} | {acc.n:,}/{target:,} | {(now-start)/60:.1f} min',flush=True);last=now
    acc.validate()
    if acc.n!=target:raise ValueError('Source generated count mismatch')
    if target==meta['n_generated'] and encode(acc.fates)!={str(k):int(v) for k,v in meta['fate_counts'].items() if v}:raise ValueError('Source fate count mismatch')
    if cache_signature(meta,thresholds)!=signature['input']:raise ValueError('Source changed during scan')
    result=acc.metadata(); result.update(model=model,energy=energy,thresholds=list(thresholds),signature=signature,full_statistics=target==meta['n_generated'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix='.npz',delete=False) as f: tmp=Path(f.name)
    try:
        np.savez_compressed(tmp,metadata=json.dumps(result),**acc.h); os.replace(tmp,dest)
    finally:
        if tmp.exists():tmp.unlink()
    print(f'DONE {dest} | {acc.n:,} events | {(time.monotonic()-start)/60:.2f} min',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='production');p.add_argument('--rerun-source',default='production_rerun_10M');p.add_argument('--out',default='fsi_production_v1')
    p.add_argument('--model',nargs='+',choices=fd.ACTIVE_MODELS,default=fd.ACTIVE_MODELS);p.add_argument('--energy',nargs='+',type=int,choices=fd.ENERGIES,default=fd.ENERGIES)
    p.add_argument('--threshold',nargs='+',type=int,default=THRESHOLDS);p.add_argument('--step',default='32 MB');p.add_argument('--max-events',type=int);p.add_argument('--force',action='store_true')
    args=p.parse_args(); ts=tuple(sorted(set(args.threshold)))
    if min(ts)<0 or 0 not in ts or (args.max_events is not None and args.max_events<1):p.error('Require zero and nonnegative thresholds; positive max-events')
    from fsi_validation import load_source
    failed=[]
    for m in dict.fromkeys(args.model):
        for e in dict.fromkeys(args.energy):
            try:scan(load_source(m,e,args.source,args.rerun_source),args.out,ts,args.step,args.max_events,args.force)
            except Exception as ex:
                import traceback;traceback.print_exc();failed.append((m,e,str(ex)))
    if failed:raise SystemExit(f'Failed samples: {failed}')

if __name__=='__main__':main()
