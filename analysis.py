"""Streaming pion-absorption analysis. Energies in MeV except ROOT Eh (GeV)."""
from pathlib import Path
from collections import Counter
import argparse
import json
import random
import csv
import warnings
import numpy as np
import awkward as ak
import uproot

BASE = Path('/exp/sbnd/data/users/kplows/matt/hadron_scattering')
MODELS = ('hA2018','hN2018','hA2025','hN2025','INCLv5','INCLv6','G4')
ENERGIES = (70,118,162,239,330)
# Override only if on-disk generator names differ from display labels.
DIRECTORIES = {m:m for m in MODELS}
BRANCHES = ['probe_fsi','nh','pdgh','Eh']
MASS = {2212:938.2720813,2112:939.5654133,1000010020:1875.612943,
        1000010030:2808.921132,1000020030:2808.391607,1000020040:3727.379406}
D = 1000010020
EDGES = np.arange(0.,3000.1,2.)
OBS = ('tot_p_ke','lead_p_ke','tot_n_ke','lead_n_ke','tot_pn_ke','tot_had_ke',
       'visible_ke','tot_had_ke_legacy','visible_ke_legacy')


def sample_directory(model, energy, base=BASE):
    parent = Path(base)/DIRECTORIES[model]
    matches=[]
    for path in parent.iterdir():
        if not path.is_dir(): continue
        s=path.name.lower().replace('mev','').replace('gev','').strip('_ ')
        try:
            val=float(s)
        except ValueError:
            continue
        if abs(val-energy)<1e-6 or abs(val*1000-energy)<1e-6:
            matches.append(path)
    if len(matches)!=1:
        raise ValueError(f'{model} {energy}: expected one KE directory, found {matches}; inspect {parent}')
    return matches[0]


def files(model, energy, kind='ginuke', base=BASE):

    sample_dir = sample_directory(model, energy, base)

    suffix = {
        'ginuke': '*.ginuke.root',
        'ghep': '*.ghep.root',
    }[kind]

    # Regenerated single-file production.
    # Do NOT fall back to the old duplicated samples.
    if model in ('INCLv5', 'G4'):

        out = sorted(
            str(p) for p in sample_dir.glob(suffix)
            if p.is_file()
        )

        if len(out) != 1:
            raise ValueError(
                f'{model} {energy}: expected exactly one '
                f'regenerated {kind} file in {sample_dir}, '
                f'found {out}'
            )

        return out

    # Original hashed production layout.
    directory = sample_dir / kind

    out = sorted(
        str(p) for p in directory.glob(
            '[0-9a-fA-F][0-9a-fA-F]/' + suffix
        )
        if p.is_file()
    )

    if not out:
        raise FileNotFoundError(
            f'No {suffix} in {directory}'
        )

    return out


def checked_tree(f):
    """Validate tree metadata before attempting to read event arrays."""
    if 'ginuke' not in f:
        raise ValueError(f'Missing ginuke tree; keys: {f.keys()}')
    t=f['ginuke']
    missing=set(BRANCHES)-set(t.keys())
    if missing: raise ValueError(f'Missing required branches: {sorted(missing)}')
    if t.num_entries <= 0: raise ValueError('ginuke tree contains zero entries')
    return t


def file_record(path, status, entries=None, error=None):
    return dict(file=str(path),status=status,entries=entries,
                error_type=type(error).__name__ if error is not None else '',
                error=str(error) if error is not None else '')


def write_manifest(records, out, stem):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for tag,rows in (('manifest',records),('bad_files',[r for r in records if r['status']!='ok'])):
        target=out/f'{stem}_{tag}.csv'; tmp=target.with_suffix('.csv.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['file','status','entries','error_type','error'])
            writer.writeheader(); writer.writerows(rows)
        tmp.replace(target)


def inspect_schema(model,energy,base=BASE,ncheck=10,out='results'):
    """Check metadata in first ncheck files; ncheck=None checks every file."""
    if ncheck is not None and ncheck<1: raise ValueError('ncheck must be positive')
    paths=files(model,energy,base=base)
    records=[]; branches=None; first=None
    for path in paths[:ncheck]:
        try:
            with uproot.open(path) as f:
                t=checked_tree(f)
                entries=int(t.num_entries)
                if branches is None: branches=t.typenames(); first=path
            records.append(file_record(path,'ok',entries))
        except Exception as exc:
            records.append(file_record(path,'metadata_error',error=exc))
    stem=f'{model}_{energy}_'+('audit' if ncheck is None else f'inspect{ncheck}')
    write_manifest(records,out,stem)
    bad=[r for r in records if r['status']!='ok']; good=[r for r in records if r['status']=='ok']
    return dict(model=model,energy=energy,nfiles=len(paths),nfiles_checked=len(records),
                nvalid=len(good),ninvalid=len(bad),entries_checked=sum(r['entries'] for r in good),
                file=first,entries_first=good[0]['entries'] if good else None,branches=branches,
                invalid_files=bad[:10],bad_files_csv=str(Path(out)/f'{stem}_bad_files.csv'),
                manifest_csv=str(Path(out)/f'{stem}_manifest.csv'))


def particles(a):
    """Trim fixed-size ROOT arrays as well as already jagged arrays to nh."""
    p=ak.values_astype(a['pdgh'],np.int64)
    e=ak.values_astype(a['Eh'],np.float64)*1000.
    nh=a['nh']
    if bool(ak.any((nh<0)|(nh>ak.num(p,axis=1))|(nh>ak.num(e,axis=1)))):
        raise ValueError('Invalid nh or truncated final-state arrays')
    # Convert regular arrays to variable-length to guarantee event-wise masking.
    p=ak.from_regular(p,axis=1)
    e=ak.from_regular(e,axis=1)
    p=p[ak.local_index(p,axis=1)<nh]
    e=e[ak.local_index(e,axis=1)<nh]
    return p,e


def nuclear(p):
    A=(p//10)%1000
    Z=(p//10000)%1000
    ion=(p>=1000000000)&(p<1100000000)&(A>=2)&(Z<=A)
    return A,Z,ion


def classify_particles(p,e):
    A,Z,ion=nuclear(p)
    proton=p==2212; neutron=p==2112; deuteron=p==D
    # A<=4 is an explicit analysis proxy, not a truth label for nuclear origin.
    light=ion&(A<=4)
    heavy=ion&(A>4)
    m=ak.where(ion,A*931.49410242,np.nan)
    for code,mass in MASS.items(): m=ak.where(p==code,mass,m)
    ke=e-m
    legacy_m=ak.where(ion,A*931.49410242,m)
    legacy_ke=e-legacy_m
    pion=(abs(p)==211)|(p==111)
    # Ignore photons and heavy fragments for LADS; keep other particles as X.
    other=~(proton|neutron|deuteron|heavy|(p==22)|pion)
    return dict(A=A,Z=Z,ion=ion,light=light,heavy=heavy,p=proton,n=neutron,
                d=deuteron,pion=pion,other=other,ke=ke,legacy_ke=legacy_ke)


def count(mask): return ak.to_numpy(ak.sum(mask,axis=1)).astype(np.int64)


def topology(c,threshold):
    # Zero threshold counts p/n/d by identity even if stored E-m is slightly negative.
    pass_ke=True if threshold==0 else (c['ke']>threshold)
    np_,nn,nd=(count(c[x]&pass_ke) for x in ('p','n','d'))
    nx=count(c['other']) # conservative: unmodelled particles stay X at all thresholds
    npi=count(c['pion'])
    selected=(np_+nd>=2)&(npi==0)
    return np_,nn,nd,nx,npi,selected


def topology_counts(c,threshold):
    p,n,d,x,pi,sel=topology(c,threshold)
    values=np.stack((p,n,d,x),axis=1)[sel]
    if len(values)==0: return Counter(),0
    unique,counts=np.unique(values,axis=0,return_counts=True)
    return Counter({','.join(map(str,v)):int(k) for v,k in zip(unique,counts)}),int(sel.sum())


def lads_legacy_counts(p,e,threshold):
    """Exact prior LADS notebook semantics: |PDG|, >= threshold, one heavy ion allowed."""
    ap=abs(p); A=(ap//10)%1000; ion=ap>=1000000000
    masks=[]
    for code in (2212,2112,D):
        mass=MASS[code] if code!=D else 1875.61294257
        masks.append(count((ap==code)&(ak.where(e>mass,e-mass,0.)>=threshold)))
    pp,nn,dd=masks
    extra=(count(ion&(A<=4)&(ap!=D))>0)|(count(ion&(A>4))>1)
    selected=(pp+dd>=2)&(count((ap==211)|(ap==111))==0)
    vals=np.stack((pp,nn,dd,extra.astype(np.int64)),axis=1)[selected]
    if not len(vals): return Counter()
    v,k=np.unique(vals,axis=0,return_counts=True)
    return Counter({','.join(map(str,x)):int(n) for x,n in zip(v,k)})


def kinematics(c,threshold):
    p,n,light,ion,Z,A=(c[k] for k in ('p','n','light','ion','Z','A'))
    ke=c['ke']; old=c['legacy_ke']
    passed=(ke>threshold) if threshold else ak.ones_like(ke,dtype=bool)
    pp=p&passed; nn=n&passed
    ll=light&((ke>threshold*A) if threshold else ak.ones_like(ke,dtype=bool))
    # Legacy uses the old A*u mass prescription, and includes heavy nuclei.
    oldpass=(old>threshold) if threshold else ak.ones_like(old,dtype=bool)
    oldion=ion&((old>threshold*A) if threshold else ak.ones_like(old,dtype=bool))
    def total(v,mask): return ak.to_numpy(ak.sum(v[mask],axis=1))
    def lead(mask): return ak.to_numpy(ak.drop_none(ak.max(ke[mask],axis=1,mask_identity=True)))
    tp=total(ke,pp); tn=total(ke,nn)
    return {'tot_p_ke':tp,'tot_n_ke':tn,'tot_pn_ke':tp+tn,
            'lead_p_ke':lead(pp),'lead_n_ke':lead(nn),
            'tot_had_ke':total(ke,pp|nn|ll),'visible_ke':total(ke,pp|(ll&(Z>0))),
            'tot_had_ke_legacy':total(old,(p|n)&oldpass|oldion),
            'visible_ke_legacy':total(old,(p&oldpass)|(oldion&(Z>0)))}


def chunks(path,step='64 MB',extra=()):
    with uproot.open(path) as f:
        t=checked_tree(f)
        yield from t.iterate(BRANCHES+list(extra),step_size=step,library='ak')


class InputFileError(Exception):
    """An input could not be opened or fully decoded."""


def validated_chunks(path,step='64 MB',with_iev=False):
    """Catch errors in input reading, not exceptions in histogram/physics code."""
    try:
        with uproot.open(path) as f:
            t=checked_tree(f)
            expected=t.num_entries; seen=0
            extra=['iev'] if with_iev and 'iev' in t.keys() else []
            for a in t.iterate(BRANCHES+extra,step_size=step,library='ak'):
                seen+=len(a)
                yield a
            if seen!=expected:
                raise ValueError(f'Read {seen} of {expected} declared entries')
    except Exception as exc:
        raise InputFileError(f'{type(exc).__name__}: {exc}') from exc


def process_file(path,step='64 MB'):
    """Keep one file's accumulators isolated until all baskets have been read."""
    fates=Counter(); pdgs=Counter(); counts={str(t):Counter() for t in (0,30)}
    nsel={str(t):0 for t in (0,30)}
    legacy={str(t):Counter() for t in (0,30)}
    hist={f'{t}_{k}':np.zeros(len(EDGES)-1,dtype=np.int64) for t in (0,5) for k in OBS}
    flow={k:dict(under=0,over=0,nonfinite=0,entries=0) for k in hist}
    nall=nabs=n_pion=n_bad_nucleons=0
    for a in validated_chunks(path,step):
        fate=ak.to_numpy(a['probe_fsi']); v,k=np.unique(fate,return_counts=True)
        fates.update({int(x):int(y) for x,y in zip(v,k)})
        nall+=len(a); a=a[fate==5]; nabs+=len(a)
        if not len(a): continue
        try:
            p,e=particles(a)
        except ValueError as exc:
            raise InputFileError(f'Invalid particle arrays: {exc}') from exc
        c=classify_particles(p,e)
        flat=ak.to_numpy(ak.flatten(p)); v,k=np.unique(flat,return_counts=True)
        pdgs.update({int(x):int(y) for x,y in zip(v,k)})
        n_pion+=int(np.count_nonzero(count(c['pion'])))
        n_bad_nucleons+=int(ak.sum((c['p']|c['n'])&(~np.isfinite(c['ke'])|(c['ke']<-.1))))
        for t in (0,30):
            cc,nn=topology_counts(c,t); counts[str(t)].update(cc); nsel[str(t)]+=nn
            legacy[str(t)].update(lads_legacy_counts(p,e,t))
        for t in (0,5):
            for obs,vals in kinematics(c,t).items():
                key=f'{t}_{obs}'; valid=np.isfinite(vals); a1=vals[valid]
                h,_=np.histogram(a1,bins=EDGES); hist[key]+=h
                flow[key]['under']+=int((a1<EDGES[0]).sum())
                flow[key]['over']+=int((a1>EDGES[-1]).sum())
                flow[key]['nonfinite']+=int((~valid).sum()); flow[key]['entries']+=len(vals)
    assert sum(fates.values())==nall and fates.get(5,0)==nabs
    for t in nsel: assert sum(counts[t].values())==nsel[t]
    for key,h in hist.items():
        fl=flow[key]; assert h.sum()+fl['under']+fl['over']+fl['nonfinite']==fl['entries']
    return dict(fates=fates,pdgs=pdgs,counts=counts,nsel=nsel,legacy=legacy,hist=hist,flow=flow,
                nall=nall,nabs=nabs,n_pion=n_pion,n_bad_nucleons=n_bad_nucleons)


def process(model,energy,out='results',base=BASE,max_files=None,step='64 MB',seed=42):
    paths=files(model,energy,base=base)
    n_available=len(paths)
    if max_files is not None:
        if max_files<1: raise ValueError('max_files must be positive')
        paths=sorted(random.Random(seed).sample(paths,min(max_files,len(paths))))
    fates=Counter(); pdgs=Counter(); counts={str(t):Counter() for t in (0,30)}
    nsel={str(t):0 for t in (0,30)}
    legacy={str(t):Counter() for t in (0,30)}
    hist={f'{t}_{k}':np.zeros(len(EDGES)-1,dtype=np.int64) for t in (0,5) for k in OBS}
    flow={k:dict(under=0,over=0,nonfinite=0,entries=0) for k in hist}
    nall=nabs=n_pion=n_bad_nucleons=0
    records=[]; good_paths=[]
    run_tag='' if len(paths)==n_available else f'_test{len(paths)}_seed{seed}'
    stem=f'{model}_{energy}{run_tag}_process'
    for i,path in enumerate(paths):
        try:
            result=process_file(path,step)
        except InputFileError as exc:
            records.append(file_record(path,'read_error',error=exc))
            print(f'SKIP {path}: {exc}',flush=True)
        else:
            # Commit only after the entire file has been processed successfully.
            fates.update(result['fates']); pdgs.update(result['pdgs'])
            for t in counts:
                counts[t].update(result['counts'][t]); nsel[t]+=result['nsel'][t]
                legacy[t].update(result['legacy'][t])
            for key in hist:
                hist[key]+=result['hist'][key]
                for k in flow[key]: flow[key][k]+=result['flow'][key][k]
            nall+=result['nall']; nabs+=result['nabs']; n_pion+=result['n_pion']
            n_bad_nucleons+=result['n_bad_nucleons']
            good_paths.append(path); records.append(file_record(path,'ok',result['nall']))
        if (i+1)%10==0 or i+1==len(paths):
            print(f'{model} {energy}: {i+1}/{len(paths)} attempted, {len(good_paths)} good, {i+1-len(good_paths)} skipped, {nall:,} events, {nabs:,} abs',flush=True)
            write_manifest(records,out,stem)
    bad=[r for r in records if r['status']!='ok']
    if not good_paths:
        print(f'WARNING: no readable files for {model} {energy}; no histogram output',flush=True)
        return None
    assert sum(fates.values())==nall and fates.get(5,0)==nabs
    for t in nsel: assert sum(counts[t].values())==nsel[t]
    for key,h in hist.items():
        fl=flow[key]; assert h.sum()+fl['under']+fl['over']+fl['nonfinite']==fl['entries']
    meta=dict(model=model,energy=energy,n_files=len(good_paths),n_files_available=n_available,
              n_files_attempted=len(paths),n_files_skipped=len(bad),
              complete=(len(good_paths)==n_available),n_generated=nall,n_abs=nabs,n_lads=nsel,
              fate_counts=dict(fates),pdg_counts=dict(pdgs),abs_with_pion=n_pion,
              bad_nucleon_particles=n_bad_nucleons,topologies={k:dict(v) for k,v in counts.items()},
              flow=flow,files=good_paths,skipped_files=bad,seed=seed,definition_version=2, lads_legacy={k:dict(v) for k,v in legacy.items()})
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    # Incomplete productions must not overwrite a previously complete result.
    suffix=run_tag+('_partial' if bad else '')
    target=out/f'{model}_{energy}{suffix}.npz'; tmp=out/f'{target.stem}.tmp.npz'
    np.savez_compressed(tmp,edges=EDGES,metadata=np.array(json.dumps(meta)),**hist)
    tmp.replace(target)
    print(f'{model} {energy}: {len(good_paths)}/{len(paths)} files processed; {len(bad)} skipped; {nall:,} entries',flush=True)
    if len(paths)==n_available and nall!=100_000_000: print(f'WARNING: expected 100M, found {nall:,}',flush=True)
    return target


def load(model,energy,out='results',suffix=''):
    path=Path(out)/f'{model}_{energy}{suffix}.npz'
    with np.load(path,allow_pickle=False) as a:
        return json.loads(a['metadata'].item()),{k:a[k].copy() for k in a.files if k!='metadata'}


def find_events(model,energy,n=5,base=BASE,max_files=1,topo=None,threshold=0,step='16 MB'):
    """Return file-local entry and iev; warn and continue on unreadable inputs.
    max_files limits attempted files, including unreadable files.
    """
    refs=[]; paths=files(model,energy,base=base)
    if n<=0: return refs
    for path in paths[:max_files]:
        offset=0; local=[]
        try:
            for a in validated_chunks(path,step,with_iev=True):
                m=ak.to_numpy(a['probe_fsi']==5); idx=np.flatnonzero(m); b=a[m]
                if topo is not None and len(b):
                    p,e=particles(b); c=classify_particles(p,e)
                    pp,nn,dd,xx,pi,sel=topology(c,threshold)
                    keep=(pp==topo[0])&(nn==topo[1])&(dd==topo[2])&(xx==0)&(pi==0)
                    idx=idx[keep]
                for j in idx:
                    local.append(dict(model=model,energy=energy,file=path,entry=offset+int(j),
                                      iev=int(a['iev'][j]) if 'iev' in a.fields else None))
                    if len(refs)+len(local)>=n: return refs+local
                offset+=len(a)
            refs.extend(local)
        except InputFileError as exc:
            warnings.warn(f'Skipping {path}: {exc}')
    return refs


def show_event(ref):
    import pandas as pd
    with uproot.open(ref['file']) as f:
        t=f['ginuke']; i=ref['entry']
        names=BRANCHES+[b for b in ('iev','pxh','pyh','pzh','cth','mh') if b in t.keys()]
        a=t.arrays(names,entry_start=i,entry_stop=i+1,library='ak')
    if not len(a): raise IndexError(i)
    p,e=particles(a); c=classify_particles(p,e)
    ke=ak.to_list(c['ke'][0]); codes=ak.to_list(p[0]);
    print(f"{ref['file']} entry={i} iev={int(a['iev'][0]) if 'iev' in names else '?'} fate={int(a['probe_fsi'][0])}")
    result=pd.DataFrame({'pdg':codes,'E_MeV':ak.to_list(e[0]),'KE_MeV':ke,
                         'A':ak.to_list(ak.where(c['ion'],c['A'],0)[0]),
                         'heavy_ion':ak.to_list(c['heavy'][0])})
    for b in names:
        if b not in BRANCHES+['iev']:
            result[b]=ak.to_list(a[b][0])[:len(codes)]
    return result


def ghep_candidates(ref,base=BASE):
    """Exact basename match only. Do not assume hash directories or entries align."""
    name=Path(ref['file']).name.removesuffix('.ginuke.root')+'.ghep.root'
    return [p for p in files(ref['model'],ref['energy'],'ghep',base) if Path(p).name==name]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',default=str(BASE)); ap.add_argument('--out',default='results')
    ap.add_argument('--model',choices=MODELS,nargs='+',default=list(MODELS))
    ap.add_argument('--energy',type=int,choices=ENERGIES,nargs='+',default=list(ENERGIES))
    ap.add_argument('--max-files',type=int); ap.add_argument('--step',default='64 MB')
    ap.add_argument('--seed',type=int,default=42)
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--inspect',action='store_true')
    modes.add_argument('--audit',action='store_true',help='Check metadata in every file, without reading event baskets')
    ap.add_argument('--ncheck',type=int,default=10,help='Number of files to check in inspect mode')
    args=ap.parse_args()
    for model in args.model:
        for energy in args.energy:
            if args.inspect or args.audit: print(json.dumps(inspect_schema(model,energy,args.base,None if args.audit else args.ncheck,args.out),indent=2))
            else: print(process(model,energy,args.out,args.base,args.max_files,args.step,args.seed))
if __name__=='__main__': main()
