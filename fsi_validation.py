#!/usr/bin/env python3
"""Phase 1: validate ginuke fate/particle semantics before all-fate production.
Run from hadron_studies, with analysis.py and inclusive_topologies.py alongside.
No edits to the legacy production, no GHEP access and no absolute cross sections.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import fsi_definitions as fd

OPTIONAL = ('iev','probe','tgt','ke','dist','np','nn','npip','npi0','npim',
            'pxh','pyh','pzh','ph','cth','mh')
VECTORS = {'pxh','pyh','pzh','ph','cth','mh'}


def counts_into(counter, *columns):
    """Update a Counter with integer scalar or tuple keys."""
    if len(columns)==1:
        vals, nums=np.unique(columns[0],return_counts=True)
        counter.update({int(v):int(n) for v,n in zip(vals,nums)})
    else:
        vals, nums=np.unique(np.column_stack(columns),axis=0,return_counts=True)
        counter.update({tuple(map(int,v)):int(n) for v,n in zip(vals,nums)})


def encode(counter):
    return {','.join(map(str,k)) if isinstance(k,tuple) else str(k):int(v)
            for k,v in sorted(counter.items())}


def load_source(model,energy,source='production',rerun_source='production_rerun_10M',allow_partial=False):
    from inclusive_topologies import source_metadata
    directory=rerun_source if model in fd.RERUN_MODELS else source
    meta=source_metadata(directory,model,energy,allow_partial)
    if meta is None:
        raise FileNotFoundError(f'No usable source for {model} {energy} in {directory}')
    if not allow_partial and not meta.get('complete',False):
        raise ValueError('Incomplete source; use --allow-partial only intentionally')
    if model in fd.RERUN_MODELS and len(meta['files']) != 1:
        raise ValueError(f'{model} {energy}: expected regenerated single-file metadata')
    if model in fd.RERUN_MODELS:
        # Old production used model/energy/ginuke/hash/file.
        if Path(meta['files'][0]).parent.name.lower() == 'ginuke' or 'ginuke' in Path(meta['files'][0]).parts[-3:-1]:
            raise ValueError('Old hashed INCL/G4 input rejected')
    expected={int(k):int(v) for k,v in meta['fate_counts'].items()}
    if sum(expected.values())!=meta['n_generated'] or expected.get(5,0)!=meta['n_abs']:
        raise ValueError('Source fate counts do not close')
    return meta


def source_signature(meta,max_events,seed,windows,examples):
    from inclusive_topologies import cache_signature
    return {'definition_version':fd.DEFINITION_VERSION,
            'source':cache_signature(meta,()),'fate_counts':meta['fate_counts'],
            'max_events':max_events,'seed':seed,'windows':windows,'examples':examples}


def choose_ranges(entries,take,windows=10):
    """Disjoint evenly distributed intervals, exactly take entries."""
    if not 0 < take <= entries or windows<1:
        raise ValueError('Invalid range request')
    if take==entries: return [(0,entries)]
    nw=min(windows,take,entries)
    # Partition entries, allocate each window a share of requested events.
    edges=[i*entries//nw for i in range(nw+1)]
    sizes=[(i+1)*take//nw-i*take//nw for i in range(nw)]
    result=[]
    for lo,hi,n in zip(edges,edges[1:],sizes):
        if n:
            start=lo+(hi-lo-n)//2
            result.append((start,start+n))
    assert sum(b-a for a,b in result)==take
    return result


def _trim(a,name,ak):
    arr=ak.from_regular(a[name],axis=1)
    nh=a['nh']
    if bool(ak.any((nh<0)|(nh>ak.num(arr,axis=1)))):
        raise ValueError(f'Invalid {name} array length vs nh')
    return arr[ak.local_index(arr,axis=1)<nh]


class Accumulator:
    def __init__(self,example_limit=5):
        self.n=0
        self.fates=Counter(); self.channels=Counter(); self.joint=Counter()
        self.pdgs=Counter(); self.pdg_by_fate=Counter()
        self.pion_multiplicity=Counter(); self.single_plus_breakup=Counter()
        self.dist_joint=Counter(); self.photons_joint=Counter()
        self.diagnostics=Counter(); self.diagnostic_denominators=Counter(); self.coverage=Counter(); self.kin=defaultdict(Counter)
        self.examples=defaultdict(list); self.example_limit=example_limit
        self.schema=[]; self.ranges=[]

    def update(self,a,path,start,energy):
        import awkward as ak
        import analysis as ana
        n=len(a)
        if not n: return
        self.n+=n
        fields=set(a.fields)
        for name in OPTIONAL:
            if name in fields: self.coverage[name]+=n
        fate=ak.to_numpy(a['probe_fsi']).astype(np.int64)
        p,e=ana.particles(a) # exact archive trim and GeV -> MeV convention
        count=ana.count
        A,Z,ion=ana.nuclear(p)
        baryon=(p==2212)|(p==2112)|(ion&(A<=4))
        heavy=ion&(A>4)
        npip,npi0,npim=(count(p==code) for code in (211,111,-211))
        channel=fd.pion_channel(npip,npi0,npim)
        nb=count(baryon); ng=count(p==22); nhvy=count(heavy)
        counts_into(self.fates,fate); counts_into(self.channels,channel)
        counts_into(self.joint,fate,channel)
        counts_into(self.pion_multiplicity,npip,npi0,npim)
        counts_into(self.photons_joint,fate,channel,np.minimum(ng,4))
        sp=channel==1
        counts_into(self.single_plus_breakup,fate[sp],(nb[sp]>0).astype(int),(nhvy[sp]>0).astype(int))
        flat=ak.to_numpy(ak.flatten(p))
        broadcast_fate=ak.broadcast_arrays(p,fate)[1]
        counts_into(self.pdgs,flat)
        counts_into(self.pdg_by_fate,ak.to_numpy(ak.flatten(broadcast_fate)),flat)
        flags={}
        expected=fd.expected_channel(fate)
        flags['nominal_fate_channel_mismatch']=(expected>=0)&(expected!=channel)
        flags['unmapped_code']=~np.isin(fate,list(fd.FATE_NAMES))
        flags['code2_single_pim']=(fate==2)&(channel==3)
        flags['code1_not_single_pip']=(fate==1)&~sp
        flags['code5_with_pion']=(fate==5)&(channel!=0)
        flags['code3_with_emitted_baryon']=(fate==3)&(nb>0)
        flags['zero_pion_with_two_or_more_photons']=(channel==0)&(ng>=2)
        flags['unmodelled_light_ion']=count(ion&(A<=4)&~((p==fd.SPECIES['d'])|(p==fd.SPECIES['t'])|(p==fd.SPECIES['he3'])|(p==fd.SPECIES['alpha'])))>0
        for branch,derived in [('np',count(p==2212)),('nn',count(p==2112)),('npip',npip),('npi0',npi0),('npim',npim)]:
            if branch in fields:
                flags[branch+'_counter_mismatch']=ak.to_numpy(a[branch])!=derived
        if 'probe' in fields: flags['unexpected_probe']=ak.to_numpy(a['probe'])!=211
        if 'tgt' in fields: flags['unexpected_target']=ak.to_numpy(a['tgt'])!=1000180400
        if 'ke' in fields:
            incoming=ak.to_numpy(a['ke'])*1000.
            flags['incoming_ke_not_nominal']=~np.isfinite(incoming)|(np.abs(incoming-energy)>fd.KE_SHIFT_MEV)
        else:
            incoming=np.full(n,float(energy))
        if 'dist' in fields:
            dist=ak.to_numpy(a['dist'])
            status=np.where(~np.isfinite(dist),2,np.where(dist<0,0,1))
            counts_into(self.dist_joint,fate,channel,status)
            flags['code1_nonnegative_dist']=(fate==1)&(status==1)
            flags['dist_negative_not_minus_one']=np.isfinite(dist)&(dist<0)&(dist!=-1)
        else:
            counts_into(self.dist_joint,fate,channel,np.full(n,3))
        # Only recorded pion identity is used for channel assignment; no KE threshold.
        pion_plus_ke=ak.to_numpy(ak.sum(e[p==211]-fd.MASS[211],axis=1))
        delta=pion_plus_ke-incoming
        flags['code1_single_pip_ke_changed']=(fate==1)&sp&np.isfinite(delta)&(np.abs(delta)>fd.KE_SHIFT_MEV)
        flags['single_pip_ke_nonfinite']=sp&~np.isfinite(delta)
        # Optional vector schema is audited; no momentum is fabricated from E.
        vec={name:_trim(a,name,ak)*1000. for name in ('pxh','pyh','pzh','ph','mh') if name in fields}
        if 'cth' in fields: vec['cth']=_trim(a,'cth',ak)
        momentum=None; cos=None
        if all(k in vec for k in ('pxh','pyh','pzh')):
            momentum=np.sqrt(vec['pxh']**2+vec['pyh']**2+vec['pzh']**2)
            cos=vec['pzh']/ak.where(momentum>0,momentum,np.nan)
            leadcos=ak.to_numpy(ak.sum(cos[p==211],axis=1))
            flags['code1_single_pip_deflected_from_z']=(fate==1)&sp&np.isfinite(leadcos)&((1-leadcos)>fd.DEFLECTION_1_MINUS_COS)
            flags['single_pip_undefined_direction']=sp&~np.isfinite(leadcos)
        # Particle-level quality counters, using fixed PDG masses as in legacy analysis.
        for species,code in fd.SPECIES.items():
            mask=p==code; ee=e[mask]; mass=fd.MASS[code]
            ke=ee-mass
            q=self.kin[species]
            q['particles']+=int(ak.sum(mask))
            q['nonfinite_E']+=int(ak.sum(~np.isfinite(ee)))
            q['KE_below_minus_0p1_MeV']+=int(ak.sum(np.isfinite(ke)&(ke<fd.NEGATIVE_KE_MEV)))
            if momentum is not None:
                pp=momentum[mask]; valid=np.isfinite(ee)&np.isfinite(pp)
                q['vector_particles']+=int(ak.sum(mask))
                q['nonfinite_momentum']+=int(ak.sum(~np.isfinite(pp)))
                q['zero_momentum']+=int(ak.sum(pp==0))
                residual=ee-np.sqrt(pp**2+mass**2)
                q['E_minus_onshell_E_gt_1MeV']+=int(ak.sum(valid&(np.abs(residual)>fd.MASS_SHELL_RESIDUAL_MEV)))
                if 'ph' in vec:
                    ph=vec['ph'][mask]; q['ph_checked']+=int(ak.sum(mask))
                    q['ph_disagrees_gt_1MeV']+=int(ak.sum(np.isfinite(ph)&np.isfinite(pp)&(np.abs(ph-pp)>1.)))
                if 'cth' in vec:
                    cc=cos[mask]; saved=vec['cth'][mask]; good=np.isfinite(cc)&np.isfinite(saved)
                    q['cth_finite_pairs']+=int(ak.sum(good))
                    q['cth_disagrees_gt_1e-6']+=int(ak.sum(good&(np.abs(cc-saved)>1.e-6)))
            if 'mh' in vec:
                mm=vec['mh'][mask]
                q['mh_checked']+=int(ak.sum(mask))
                q['mh_nonfinite']+=int(ak.sum(~np.isfinite(mm)))
                q['mh_diff_gt_1MeV']+=int(ak.sum(np.isfinite(mm)&(np.abs(mm-mass)>1.)))
        eligible={
            'nominal_fate_channel_mismatch':expected>=0,
            'code2_single_pim':fate==2,
            'code1_not_single_pip':fate==1,
            'code5_with_pion':fate==5,
            'code3_with_emitted_baryon':fate==3,
            'zero_pion_with_two_or_more_photons':channel==0,
            'code1_single_pip_ke_changed':(fate==1)&sp&np.isfinite(delta),
            'single_pip_ke_nonfinite':sp,
        }
        if 'dist' in fields:
            eligible['code1_nonnegative_dist']=(fate==1)&np.isfinite(dist)
            eligible['dist_negative_not_minus_one']=np.isfinite(dist)&(dist<0)
        if cos is not None:
            eligible['code1_single_pip_deflected_from_z']=(fate==1)&sp&np.isfinite(leadcos)
            eligible['single_pip_undefined_direction']=sp
        for name,flag in flags.items():
            flag=np.asarray(flag,dtype=bool)
            self.diagnostics[name]+=int(flag.sum())
            self.diagnostic_denominators[name]+=int(np.count_nonzero(eligible[name])) if name in eligible else n
            remaining=self.example_limit-len(self.examples[name])
            if remaining<=0: continue
            for i in np.flatnonzero(flag)[:remaining]:
                self.examples[name].append(dict(file=str(path),entry=int(start+i),
                    iev=int(a['iev'][int(i)]) if 'iev' in fields else None,
                    fate=int(fate[i]),channel=fd.CHANNEL_NAMES[channel[i]],
                    pdg=ak.to_list(p[int(i)]),E_MeV=ak.to_list(e[int(i)]),
                    momentum_MeV_c=ak.to_list(momentum[int(i)]) if momentum is not None else None,
                    dist=float(a['dist'][int(i)]) if 'dist' in fields else None,
                    incoming_ke_MeV=float(incoming[i])))

    def report(self,meta,signature):
        # Both classification axes and auxiliary projections must close.
        assert self.n==sum(self.fates.values())==sum(self.channels.values())==sum(self.joint.values())
        assert self.n==sum(self.dist_joint.values())==sum(self.photons_joint.values())==sum(self.pion_multiplicity.values())
        for k,v in self.fates.items(): assert v==sum(n for (f,c),n in self.joint.items() if f==k)
        for k,v in self.channels.items(): assert v==sum(n for (f,c),n in self.joint.items() if c==k)
        assert self.channels[1]==sum(self.single_plus_breakup.values())
        expected={int(k):int(v) for k,v in meta['fate_counts'].items()}
        full=self.n==meta['n_generated']
        if full and self.fates!=Counter(expected): raise ValueError('Full scan fate counts disagree with source')
        if full and self.fates[5]!=meta['n_abs']: raise ValueError('Full scan absorption mismatch')
        return dict(model=meta['model'],energy=meta['energy'],signature=signature,
            n_scanned=self.n,n_generated=meta['n_generated'],full_scan=full,
            full_fate_counts=encode(Counter(expected)),fate_counts=encode(self.fates),
            channel_counts=encode(self.channels),joint=encode(self.joint),
            pdg_counts=encode(self.pdgs),pdg_by_fate=encode(self.pdg_by_fate),
            pion_multiplicity=encode(self.pion_multiplicity),single_plus_breakup=encode(self.single_plus_breakup),
            dist_joint=encode(self.dist_joint),photons_joint=encode(self.photons_joint),
            diagnostics=dict(self.diagnostics),diagnostic_denominators=dict(self.diagnostic_denominators),branch_coverage=dict(self.coverage),
            particle_quality={k:dict(v) for k,v in self.kin.items()},examples=dict(self.examples),
            schema=self.schema,ranges=self.ranges)


def _json_clean(value):
    """Strict JSON: retain nonfinite example values as null, not invalid JSON tokens."""
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,dict): return {k:_json_clean(v) for k,v in value.items()}
    if isinstance(value,list): return [_json_clean(v) for v in value]
    return value


def atomic_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile('w',dir=path.parent,prefix=path.stem+'.',suffix='.tmp',delete=False) as f:
            tmp=Path(f.name); json.dump(_json_clean(data),f,indent=2,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()


def scan(meta,out,max_events=1_000_000,seed=42,windows=10,step='64 MB',examples=5,force=False):
    import uproot
    import analysis as ana
    if max_events<0 or windows<1 or examples<0: raise ValueError('Invalid scan options')
    sig=source_signature(meta,max_events,seed,windows,examples)
    tag='full' if max_events==0 else f'n{max_events}_seed{seed}'
    path=Path(out)/f"{meta['model']}_{meta['energy']}_{tag}.json"
    if not force and path.is_file():
        old=json.loads(path.read_text())
        if old.get('signature')==sig and old.get('model')==meta['model'] and old.get('energy')==meta['energy']:
            if old.get('n_scanned')==min(max_events or meta['n_generated'],meta['n_generated']) and sum(old.get('joint',{}).values())==old['n_scanned']:
                print(f'CACHED {path}',flush=True); return old
    paths=list(meta['files'])
    if max_events: random.Random(seed).shuffle(paths)
    target=min(max_events or meta['n_generated'],meta['n_generated'])
    acc=Accumulator(examples); start=last=time.monotonic()
    for fname in paths:
        if max_events and acc.n>=target: break
        with uproot.open(fname) as f:
            tree=ana.checked_tree(f); entries=int(tree.num_entries)
            names=list(ana.BRANCHES)+[k for k in OPTIONAL if k in tree.keys()]
            typenames={k:v for k,v in tree.typenames().items() if k in names}
            # Group matching schemas, while recording all scanned ranges separately.
            schema=next((s for s in acc.schema if s['branches']==typenames),None)
            if schema is None:
                schema={'branches':typenames,'files':0,'example_file':fname,'events':0}; acc.schema.append(schema)
            schema['files']+=1
            take=min(target-acc.n,entries) if max_events else entries
            for lo,hi in choose_ranges(entries,take,windows):
                cursor=lo
                for a in tree.iterate(names,entry_start=lo,entry_stop=hi,step_size=step,library='ak'):
                    acc.update(a,fname,cursor,meta['energy']); cursor+=len(a)
                    now=time.monotonic()
                    if now-last>=15:
                        print(f"{meta['model']} {meta['energy']} | {acc.n:,}/{target:,} | {(now-start)/60:.2f} min",flush=True); last=now
                if cursor!=hi: raise ValueError(f'Short read: {fname} [{lo},{hi}) read to {cursor}')
                schema['events']+=hi-lo
                acc.ranges.append({'file':fname,'start':lo,'stop':hi,'file_entries':entries})
    if acc.n!=target: raise ValueError(f'Read {acc.n:,}, expected {target:,}')
    if source_signature(meta,max_events,seed,windows,examples)!=sig: raise ValueError('Source changed during scan')
    result=acc.report(meta,sig)
    atomic_json(path,result)
    print(f'SAVED {path} | {acc.n:,} events | {(time.monotonic()-start)/60:.2f} min',flush=True)
    return result


def load_reports(out='fsi_validation_v1',max_events=1_000_000,seed=42):
    """Load only requested scan type, with no ROOT access; missing samples reported."""
    tag='full' if max_events==0 else f'n{max_events}_seed{seed}'
    reports={}
    for m in fd.ACTIVE_MODELS:
        for e in fd.ENERGIES:
            path=Path(out)/f'{m}_{e}_{tag}.json'
            if not path.is_file(): continue
            r=json.loads(path.read_text())
            if (r['signature']['definition_version']!=fd.DEFINITION_VERSION or r['model']!=m or r['energy']!=e or r['signature']['max_events']!=max_events or r['signature']['seed']!=seed):
                raise ValueError(f'Wrong report identity: {path}')
            if sum(r['joint'].values())!=r['n_scanned'] or sum(r['fate_counts'].values())!=r['n_scanned'] or sum(r['channel_counts'].values())!=r['n_scanned']:
                raise ValueError(f'Invalid totals in {path}')
            reports[m,e]=r
    return reports


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',default='production'); ap.add_argument('--rerun-source',default='production_rerun_10M')
    ap.add_argument('--out',default='fsi_validation_v1')
    ap.add_argument('--model',nargs='+',choices=fd.ACTIVE_MODELS,default=fd.ACTIVE_MODELS)
    ap.add_argument('--energy',nargs='+',type=int,choices=fd.ENERGIES,default=fd.ENERGIES)
    ap.add_argument('--max-events',type=int,default=1_000_000,help='Cap per model/energy; 0 = full sample')
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--windows',type=int,default=10)
    ap.add_argument('--examples',type=int,default=5); ap.add_argument('--step',default='64 MB')
    ap.add_argument('--force',action='store_true'); ap.add_argument('--allow-partial',action='store_true')
    args=ap.parse_args()
    if args.max_events<0 or args.windows<1 or args.examples<0: ap.error('Invalid scan options')
    jobs=[(m,e) for m in dict.fromkeys(args.model) for e in dict.fromkeys(args.energy)]
    failures=[]
    for i,(m,e) in enumerate(jobs,1):
        print(f'[{i}/{len(jobs)}] {m} {e} MeV',flush=True)
        try:
            meta=load_source(m,e,args.source,args.rerun_source,args.allow_partial)
            scan(meta,args.out,args.max_events,args.seed,args.windows,args.step,args.examples,args.force)
        except Exception as exc:
            failures.append((m,e)); print(f'FAILED {m} {e}: {type(exc).__name__}: {exc}',flush=True)
    print(f'Finished: {len(jobs)-len(failures)}/{len(jobs)} successful; failed={failures}',flush=True)
    return int(bool(failures))


if __name__=='__main__': raise SystemExit(main())
