#!/usr/bin/env python3
"""Visible/all-hadron GST TKI supplement. Separate caches; requires original notebook 10 modules.
Visible = charged hadrons + pi0, with existing p/pi+- KE cuts; allhad = all
GST mesons/baryons, no KE cuts. No nuclei, photons, or leptons in hadron sums.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import awkward as ak
import uproot
import neutrino_kinematics as base
from neutrino_topology import MODELS, FLAVOURS, THRESHOLDS, MASSES, multiplicities, categories

VERSION = 'hadron-tki-v1.0'
COHORTS = base.COHORTS
BRANCHES = base.BRANCHES
MU_VARS = ()  # Muon histograms already exist in notebook 10.
SYSTEMS = ('visible','allhad')
TKI_SUFFIXES = ('dpt','dalpha','dphi','dptx','dpty')
# Reuse the exact original binning for direct comparison with total_*.
VARIABLES = {}
for prefix, description in [('visible','Visible hadron system'),('allhad','All GST hadrons (no KE cuts)')]:
    for suffix in ('pt','pl','pz','p',*TKI_SUFFIXES):
        label,units,edges = base.VARIABLES['total_'+suffix]
        VARIABLES[prefix+'_'+suffix] = (label.replace('Vector-summed protons',description), units, edges.copy())
HAD_VARS = tuple(VARIABLES)
TKI_VARS = tuple(f'{p}_{s}' for p in SYSTEMS for s in TKI_SUFFIXES)
load_npz, save_npz, save_json = base.load_npz, base.save_npz, base.save_json
add, col, norm, dot, unit, angle, transverse = base.add, base.col, base.norm, base.dot, base.unit, base.angle, base.transverse
bins, size_for = base.bins, base.size_for

def shift_edges(name):
    e=VARIABLES[name][2]; width=e[-1]-e[0]
    return np.linspace(-width,width,81)

# Common standard species can be classified without an extra dependency.
# The fallback is intentionally finite; unrecognized IDs are never silently dropped.
CHARGED = {211,321,2212,3222,3112,3312,3334,411,431,4122,521,541,213,323,413,433,523,543,2224,2214,1114}
NEUTRAL = {111,130,310,311,2112,221,331,113,223,333,313,421,423,511,513,531,533,3122,3212,3322,2114,4112,4132,4332,5122}
# Prefer PDGID for all nonstandard IDs; common lists avoid needing a package for p/n/pi/K etc.
try:
    from particle import PDGID
    PARTICLE_VERSION = version('particle')
except (ImportError,PackageNotFoundError):
    PDGID = None
    PARTICLE_VERSION = None

@lru_cache(None)
def classify(code):
    """Return (is outgoing hadron species, is visible species). Exclude ions.
    PDG nuclear code 10LZZZAAAI, plus fundamental leptons/photons/partons.
    """
    code=int(code); a=abs(code)
    if 1_000_000_000 <= a < 1_100_000_000: return False,False
    if a in (2212,2112,211,111,321,311,310,130,221,331,3122,3222,3212,3112,3322,3312,3334):
        return True, a in CHARGED or a==111
    if a in {1,2,3,4,5,6,11,12,13,14,15,16,17,18,21,22,23,24,25}: return False,False
    if PDGID is not None:
        pid=PDGID(code)
        if not pid.is_valid:
            raise ValueError(f'Unrecognized GST PDG ID {code}; inspect the record before defining hadron inclusion')
        if not pid.is_hadron: return False,False
        if pid.three_charge is None: raise ValueError(f'Undefined PDG charge for hadron {code}')
        return True, pid.three_charge!=0 or code==111
    if a in CHARGED or a in NEUTRAL: return True,a in CHARGED or a==111
    raise ValueError(f'Unrecognized GST PDG ID {code}; install scikit-hep particle (python -m pip install particle) or inspect the record')


def flat_stage(a,suffix):
    codes=col(ak.flatten(a['pdg'+suffix],axis=1)).astype(np.int64)
    counts=col(ak.num(a['pdg'+suffix],axis=1)).astype(np.int64)
    event=np.repeat(np.arange(len(counts)),counts)
    e=col(ak.flatten(a['E'+suffix],axis=1)).astype(float)
    p=np.column_stack([col(ak.flatten(a[k+suffix],axis=1)) for k in ('px','py','pz')]).astype(float)
    if len(event)!=len(codes) or len(e)!=len(codes) or len(p)!=len(codes): raise ValueError('GST particle branch length mismatch')
    # Check jagged structure as well as flattened lengths.
    for k in ('E','px','py','pz'):
        if not np.array_equal(col(ak.num(a[k+suffix],axis=1)),counts): raise ValueError(f'GST jagged alignment mismatch: {k+suffix}')
    unique,inverse,pop=np.unique(codes,return_inverse=True,return_counts=True)
    classes=np.asarray([classify(c) for c in unique],dtype=bool).reshape(-1,2)
    had,vis=classes[inverse].T
    if not np.isfinite(p[had]).all() or not np.isfinite(e[had]).all(): raise ValueError('Nonfinite hadron four-vector')
    return codes,event,e,p,had,vis,len(counts),dict(zip(unique.tolist(),pop.tolist()))


def vector_sum(flat,system,p_cut=0.,pi_cut=0.):
    codes,event,e,p,had,vis,n,_=flat
    if system=='allhad':
        selected=had
    elif system=='visible':
        selected=vis.copy()
        # Apply thresholds to both charge-conjugate species for a visible system.
        if p_cut>0: selected &= (np.abs(codes)!=2212) | (e-MASSES[0]>=p_cut)
        if pi_cut>0: selected &= (np.abs(codes)!=211) | (e-MASSES[2]>=pi_cut)
    else: raise ValueError(system)
    count=np.bincount(event[selected],minlength=n)
    vec=np.column_stack([np.bincount(event[selected],weights=p[selected,k],minlength=n) for k in range(3)]).astype(float)
    vec[count==0]=np.nan
    return vec,count


def system_values(p,count,z,mu):
    pt=transverse(p,z); muT=transverse(mu,z); delta=muT+pt; muhat=unit(muT)
    values={'pt':norm(pt),'pl':dot(p,z),'pz':p[:,2],'p':norm(p),
            'dpt':norm(delta),'dalpha':angle(-muT,delta),'dphi':angle(-muT,pt),
            'dptx':dot(np.cross(z,muhat),delta),'dpty':dot(-muhat,delta)}
    for v in values.values(): v[count==0]=np.nan
    return values,count==0


def accumulate(out,a,flavour,thresholds):
    nu_pdg=col(a['neu']); cc=col(a['cc']).astype(bool); nc=col(a['nc']).astype(bool)
    weights=col(a['wght']); target=col(a['tgt'])
    if np.any(nu_pdg!=FLAVOURS[flavour]) or np.any(cc&nc): raise ValueError('flavour/current flags inconsistent')
    if not np.isfinite(weights).all(): raise ValueError('nonfinite weights')
    sel=cc & (target==1000180400)
    add(out,'audit',[len(a),sel.sum(),(weights!=1).sum(),(weights[sel]!=1).sum()]); a=a[sel]
    nu=np.column_stack([col(a[k]) for k in ('pxv','pyv','pzv')]); z=unit(nu)
    mu=np.column_stack([col(a[k]) for k in ('pxl','pyl','pzl')]); el=col(a['El'])
    if not np.isfinite(z).all() or not np.isfinite(mu).all() or not np.isfinite(el).all(): raise ValueError('invalid selected neutrino/muon four-vector')
    flats={s:flat_stage(a,s) for s in ('i','f')}
    for s,flat in flats.items():
        for code,num in flat[-1].items(): add(out,f'pdg/{s}/{code}',[num])
    cache={}
    for th in thresholds:
        p1,p2,pi1,pi2=THRESHOLDS[th]; stages=[]
        for s,pc,pic in [('i',p1,pi1),('f',p2,pi2)]:
            tkey=(s,pc,pic)
            if tkey not in cache:
                cats=categories(multiplicities(a['pdg'+s],a['E'+s],pc,pic))['combined']
                cache[tkey]=cats
            vals={}; missing={}
            for system in SYSTEMS:
                key=(s,system,pc if system=='visible' else 0,pic if system=='visible' else 0)
                if key not in cache:
                    p,n=vector_sum(flats[s],system,pc,pic)
                    cache[key]=system_values(p,n,z,mu)
                v,m=cache[key]
                vals.update({system+'_'+k:x for k,x in v.items()}); missing[system]=m
            if np.any(missing['allhad'] & ~missing['visible']): raise ValueError('Visible system not subset of all hadrons')
            stages.append((cache[tkey],vals,missing))
        (i,pre,mi),(j,post,mj)=stages
        cohorts={'all':np.ones(len(a),bool),'pre0pi':i<5,'post0pi':j<5,'stable1p0pi':(i==1)&(j==1)}
        add(out,f'{th}/topology',np.bincount(i*9+j,minlength=81).reshape(9,9))
        for c,sel in cohorts.items(): add(out,f'{th}/{c}/n',[sel.sum()])
        for name in HAD_VARS:
            e=VARIABLES[name][2]; nb=size_for(e); system=name.split('_',1)[0]
            x,y=pre[name],post[name]; miss_i,miss_j=mi[system],mj[system]
            bx,by=bins(x,e,miss_i),bins(y,e,miss_j)
            valid=np.isfinite(x)&np.isfinite(y)&~miss_i&~miss_j
            delta=y[valid]-x[valid]; bs=bins(delta,shift_edges(name)); ns=size_for(shift_edges(name))
            for c,sel in cohorts.items():
                key=f'{th}/{c}/{name}'; mask=sel[valid]; ib=bx[valid][mask]; d=delta[mask]
                add(out,key+'/matrix',np.bincount((bx*nb+by)[sel],minlength=nb*nb).reshape(nb,nb))
                add(out,key+'/shift',np.bincount(bs[mask],minlength=ns))
                add(out,key+'/shift_n',np.bincount(ib,minlength=nb))
                add(out,key+'/shift_sum',np.bincount(ib,weights=d,minlength=nb))
                add(out,key+'/shift_sum2',np.bincount(ib,weights=d*d,minlength=nb))


def validate(data,thresholds):
    n=int(data['audit'][1])
    for th in thresholds:
        top=data[f'{th}/topology']; assert top.shape==(9,9) and top.sum()==n
        expected={'all':n,'pre0pi':top[:5].sum(),'post0pi':top[:,:5].sum(),'stable1p0pi':top[1,1]}
        for c,num in expected.items():
            assert data[f'{th}/{c}/n'][0]==num
            for name in HAD_VARS:
                key=f'{th}/{c}/{name}'; mat=data[key+'/matrix']; nb=size_for(VARIABLES[name][2])
                assert mat.shape==(nb,nb) and mat.sum()==num and np.all(mat>=0)
                assert data[key+'/shift'].sum()==data[key+'/shift_n'].sum()<=num
                assert np.array_equal(mat[2:,2:].sum(axis=1),data[key+'/shift_n'][2:])
                assert np.all(data[key+'/shift_n'][:2]==0)
            # Every event in the no-all-hadron bin is also missing visible hadrons.
            a=data[f'{th}/{c}/allhad_pt/matrix']; v=data[f'{th}/{c}/visible_pt/matrix']
            assert a[0,:].sum()<=v[0,:].sum() and a[:,0].sum()<=v[:,0].sum()
    # allhad observables and full-CC cohort are independent of visibility thresholds.
    for th in thresholds[1:]:
        for name in HAD_VARS:
            if name.startswith('allhad_'):
                assert np.array_equal(data[f'{th}/all/{name}/matrix'],data[f'{thresholds[0]}/all/{name}/matrix'])
    return True


def process_file(task):
    path,flavour,out,thresholds,step,force,expected=task; path=Path(path)
    try:
        st=path.stat(); sig=[VERSION,PARTICLE_VERSION,str(path.resolve()),st.st_size,st.st_mtime_ns,flavour,list(thresholds)]
        cache=Path(out)/'file_cache'/(hashlib.sha256(json.dumps(sig).encode()).hexdigest()[:24]+'.npz')
        if cache.exists() and not force:
            d=load_npz(cache); validate(d,thresholds)
            if d['audit'][0]!=expected: raise ValueError('cached entry mismatch')
            return dict(status='ok',path=str(path),cache=str(cache),entries=int(d['audit'][0]),cached=True)
        d={}
        with uproot.open(path) as f:
            tree=f['gst']; entries=int(tree.num_entries)
            if entries!=expected or entries<=0: raise ValueError(f'latest GST entries {entries}, expected {expected}')
            missing=set(BRANCHES)-set(tree.keys())
            if missing: raise ValueError(f'missing branches: {sorted(missing)}')
            for a in tree.iterate(BRANCHES,step_size=step,library='ak'): accumulate(d,a,flavour,thresholds)
        if d['audit'][0]!=entries: raise ValueError('read entry mismatch')
        validate(d,thresholds); save_npz(cache,d)
        return dict(status='ok',path=str(path),cache=str(cache),entries=entries,cached=False)
    except Exception as exc:
        return dict(status='error',path=str(path),entries=0,error=repr(exc))


def reference_inputs(ref):
    ref=Path(ref).resolve(); cfg=json.loads((ref/'kin_selection.json').read_text()); manifest=json.loads((ref/'kin_manifest.json').read_text())
    if manifest['status']!='complete': raise ValueError('Original notebook 10 production must be complete')
    if cfg['version']!=base.VERSION: raise ValueError('Unexpected reference production version')
    rows={}
    for m in cfg['models']:
        for f in cfg['flavours']:
            key=f'{m}/{f}'; r=[x for x in manifest['files'] if x['model']==m and x['flavour']==f]
            if key not in manifest['completed'] or not r or [x['path'] for x in r]!=cfg['samples'][key] or any(x['status']!='ok' for x in r) or len({x['path'] for x in r})!=len(r):
                raise ValueError(f'incomplete/ambiguous reference sample {key}')
            rows[m,f]=r
    return cfg,rows


def run(reference_run='neutrino_outputs/kinematics_full',outdir='neutrino_outputs/hadron_tki_test',models=None,flavours=None,max_files=1,thresholds=None,step_size='50 MB',workers=1,force=False):
    ref=Path(reference_run).resolve(); out=Path(outdir).resolve(); old,rows=reference_inputs(ref)
    if out==ref or ref in out.parents: raise ValueError('Use a separate output directory, not inside original kinematic run')
    models=list(models or old['models']); flavours=list(flavours or old['flavours']); thresholds=tuple(dict.fromkeys(thresholds or old['thresholds']))
    if not set(models)<=set(old['models']) or not set(flavours)<=set(old['flavours']) or not set(thresholds)<=set(old['thresholds']): raise ValueError('selection absent in reference')
    if len(set(models))!=len(models) or len(set(flavours))!=len(flavours) or workers<1 or (max_files is not None and max_files<1): raise ValueError('invalid production options')
    chosen={(m,f):rows[m,f][:max_files] for m in models for f in flavours}
    cfg=dict(version=VERSION,particle_version=PARTICLE_VERSION,models=models,flavours=flavours,thresholds=list(thresholds),max_files=max_files,reference_run=str(ref),
             samples={f'{m}/{f}':[r['path'] for r in rr] for (m,f),rr in chosen.items()},edges={k:v[2].tolist() for k,v in VARIABLES.items()},
             definitions={'visible':'charged GST hadrons + pi0; p and charged pion KE cuts (including antiparticles); other charged hadrons no cut','allhad':'all GST mesons and baryons; no KE cuts; no ions/leptons/photons','empty':'No selected hadron; dedicated bin'})
    out.mkdir(parents=True,exist_ok=True); conf=out/'kin_selection.json'
    if conf.exists() and json.loads(conf.read_text())!=cfg: raise ValueError('Different production configuration; use a new --out directory')
    save_json(conf,cfg); manifest=[]; completed=[]; audit_rows=[]
    save_json(out/'kin_manifest.json',dict(status='running',files=[],completed=[]))
    executor=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    try:
        for (m,f),rr in chosen.items():
            tasks=[(r['path'],f,out,thresholds,step_size,force,r['entries']) for r in rr]
            print(f'{m} {f}: {len(tasks)} files',flush=True); aggregate={}; failures=0
            iterator=executor.map(process_file,tasks) if executor else map(process_file,tasks)
            for k,r in enumerate(iterator,1):
                r.update(model=m,flavour=f); manifest.append(r)
                if r['status']=='ok':
                    for key,v in load_npz(r['cache']).items(): add(aggregate,key,v)
                    print(f'  {k}/{len(tasks)} {Path(r["path"]).parent.name}: {r["entries"]:,}'+(' cached' if r['cached'] else ''),flush=True)
                else:
                    failures+=1; print(f'  ERROR {r["path"]}: {r["error"]}',flush=True)
            if not failures and tasks:
                validate(aggregate,thresholds)
                if len(rr)==len(rows[m,f]):
                    original=load_npz(ref/f'kin_{m}_{f}.npz')
                    if not np.array_equal(aggregate['audit'],original['audit']): raise ValueError(f'Original audit mismatch {m}/{f}')
                    for th in thresholds:
                        if not np.array_equal(aggregate[f'{th}/topology'],original[f'{th}/topology']): raise ValueError(f'Original topology mismatch {m}/{f}/{th}')
                    del original
                    print('  Original notebook 10 topology/audit closure passed.',flush=True)
                save_npz(out/f'kin_{m}_{f}.npz',aggregate); completed.append(f'{m}/{f}')
                for key,v in sorted(aggregate.items()):
                    if key.startswith('pdg/'):
                        _,stage,code=key.split('/'); had,vis=classify(int(code))
                        audit_rows.append((m,f,stage,code,int(v[0]),int(had),int(vis)))
                print(f'  CC argon events: {aggregate["audit"][1]:,}; nonunit selected weights: {aggregate["audit"][3]:,}',flush=True)
            save_json(out/'kin_manifest.json',dict(status='running',files=manifest,completed=completed))
    finally:
        if executor: executor.shutdown()
    status='complete' if len(completed)==len(chosen) else 'incomplete'
    with (out/'pdg_inventory.csv').open('w',newline='') as stream:
        w=csv.writer(stream); w.writerow(['model','flavour','stage_i_or_f','pdg','particles','allhad_species','visible_species_before_cuts']); w.writerows(audit_rows)
    save_json(out/'kin_manifest.json',dict(status=status,files=manifest,completed=completed))
    if status!='complete': raise RuntimeError('Incomplete production; inspect log and rerun same command to resume')


def load_results(outdir):
    out=Path(outdir); cfg=json.loads((out/'kin_selection.json').read_text()); manifest=json.loads((out/'kin_manifest.json').read_text())
    if cfg['version']!=VERSION or cfg['edges']!={k:v[2].tolist() for k,v in VARIABLES.items()}: raise ValueError('cache schema differs from code')
    if manifest['status']!='complete': raise ValueError('production incomplete')
    results={}
    for m in cfg['models']:
        for f in cfg['flavours']:
            key=f'{m}/{f}'; r=[r for r in manifest['files'] if r['model']==m and r['flavour']==f]
            if key not in manifest['completed'] or [x['path'] for x in r]!=cfg['samples'][key] or any(x['status']!='ok' for x in r): raise ValueError(f'incomplete sample {key}')
            d=load_npz(out/f'kin_{m}_{f}.npz'); validate(d,cfg['thresholds'])
            if d['audit'][0]!=sum(x['entries'] for x in r): raise ValueError('aggregate entry mismatch')
            results[m,f]=d
    if any(d['audit'][3] for d in results.values()): print('WARNING: non-unit CC weights; plots use unweighted counts',flush=True)
    return results,cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run',default='neutrino_outputs/kinematics_full',help='Completed original notebook 10 cache directory')
    p.add_argument('--out',default='neutrino_outputs/hadron_tki_test'); p.add_argument('--models',nargs='+',choices=list(MODELS)); p.add_argument('--flavours',nargs='+',choices=['numu','numubar']); p.add_argument('--thresholds',nargs='+',choices=list(THRESHOLDS)); p.add_argument('--max-files',type=int,default=1); p.add_argument('--all-files',action='store_true'); p.add_argument('--workers',type=int,default=1); p.add_argument('--step-size',default='50 MB'); p.add_argument('--force',action='store_true')
    a=p.parse_args(); run(a.reference_run,a.out,a.models,a.flavours,None if a.all_files else a.max_files,a.thresholds,a.step_size,a.workers,a.force)

if __name__=='__main__': main()
