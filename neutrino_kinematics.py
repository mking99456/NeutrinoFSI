"""GST CC muon kinematic migration, independent of topology production caches.
Units GeV, GeV/c, degrees. CLI: python -u neutrino_kinematics.py --help.
Requires the v2 neutrino_topology.py in the same directory.
"""
from pathlib import Path
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import awkward as ak
import uproot
from neutrino_topology import (BASE, MODELS, FLAVOURS, EXPECTED_FILES, EXPECTED_ENTRIES,
    THRESHOLDS, discover, common_gst_jobs, gst_job_map, multiplicities, categories)

VERSION = 'kin-v1.0'
MP = 0.938272088
DEFAULT_THRESHOLDS = ('inclusive', 'p50_both', 'p50_post')
COHORTS = ('all', 'pre0pi', 'post0pi', 'stable1p0pi')
BRANCHES = ['neu','tgt','cc','nc','wght','pxv','pyv','pzv','El','pxl','pyl','pzl'] + [
    x+s for s in ('i','f') for x in ('pdg','E','px','py','pz')]
# Plot labels, units, bin edges. Special categories are stored in addition to regular bins.
VARIABLES = {}
def define(name, label, units, low, high, n):
    VARIABLES[name] = (label, units, np.linspace(low, high, n+1))
for prefix, desc in [('mu','Muon'),('lead','Leading proton'),('total','Vector-summed protons')]:
    define(prefix+'_pt',desc+' transverse momentum','GeV/c',0,2,40)
    define(prefix+'_pl',desc+' beam-longitudinal momentum','GeV/c',-1,3,40)
    define(prefix+'_pz',desc+' detector-z momentum','GeV/c',-1,3,40)
for prefix,desc in [('lead','Leading proton'),('total','Vector-summed protons')]:
    define(prefix+'_p',desc+' momentum magnitude','GeV/c',0,3,40)
    define(prefix+'_ke',desc+' kinetic energy (sum for total)','GeV',0,2,40)
define('total_scalar_pt','Scalar sum of proton transverse momenta','GeV/c',0,3,40)
for prefix,desc in [('lead','Leading proton'),('total','Vector-summed protons')]:
    for var,label,units,low,high,n in [
        ('dpt','δpT','GeV/c',0,2,40),('dalpha','δαT','deg',0,180,36),
        ('dphi','δφT','deg',0,180,36),('dptx','δpT,x','GeV/c',-1.5,1.5,40),
        ('dpty','δpT,y','GeV/c',-1.5,1.5,40)]:
        define(f'{prefix}_{var}',f'{desc}: {label}',units,low,high,n)
    for variant in ('cal','true'):
        for var,label,units,low,high,n in [
            ('pl','missing longitudinal momentum','GeV/c',-2,2,40),
            ('pn','missing momentum magnitude','GeV/c',0,3,40),
            ('alpha3d','α3D','deg',0,180,36),('phi3d','φ3D','deg',0,180,36),
            ('pnpar','missing momentum parallel to q','GeV/c',-2,2,40),
            ('pnperp','missing momentum perpendicular to q','GeV/c',0,2,40)]:
            define(f'{prefix}_{variant}_{var}',f'{desc}, {variant}: {label}',units,low,high,n)
MU_VARS = tuple(k for k in VARIABLES if k.startswith('mu_'))
HAD_VARS = tuple(k for k in VARIABLES if not k.startswith('mu_'))


def load_npz(path):
    with np.load(path,allow_pickle=False) as f: return {k:f[k] for k in f.files}
def save_npz(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp.npz'); np.savez_compressed(tmp,**data); tmp.replace(path)
def save_json(path,data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path)
def add(out,key,x):
    if key in out: out[key]+=x
    else: out[key]=np.array(x,copy=True)
def col(x): return np.asarray(ak.to_numpy(x))
def norm(v): return np.linalg.norm(v,axis=1)
def dot(a,b): return np.einsum('ij,ij->i',a,b)
def unit(v):
    n=norm(v); return np.divide(v,n[:,None],out=np.full_like(v,np.nan,dtype=float),where=n[:,None]>1e-12)
def angle(a,b):
    return np.degrees(np.arccos(np.clip(dot(unit(a),unit(b)),-1,1)))
def transverse(v,z): return v-dot(v,z)[:,None]*z


def bins(values,edges,missing=None):
    """0=no proton, 1=undefined/ineligible, 2=underflow, 3..N+2 physical, N+3 overflow."""
    values=np.asarray(values); n=len(edges)-1
    finite=np.isfinite(values)
    ix=np.full(len(values),1,dtype=np.int64)
    v=values[finite]; raw=np.searchsorted(edges,v,side='right')-1
    raw[v==edges[-1]]=n-1
    ix[finite]=np.clip(raw+3,2,n+3)
    if missing is not None: ix[missing]=0
    return ix

def size_for(edges): return len(edges)+3

def shift_edges(name):
    e=VARIABLES[name][2]; width=e[-1]-e[0]
    return np.linspace(-width,width,81)


def proton_vectors(a,suffix,threshold,z):
    """Flatten jagged collections, using event indices for vector sums and leading proton.
    Leading = greatest |p|, first in record on ties. Inclusive means no KE cut.
    """
    pdg=a['pdg'+suffix]; energy=a['E'+suffix]
    select=(pdg==2212)
    if threshold>0: select=select & (energy-MP>=threshold)
    counts=col(ak.sum(select,axis=1)).astype(np.int64); n=len(counts)
    event=np.repeat(np.arange(n),counts)
    p=np.column_stack([col(ak.flatten(a[k+suffix][select],axis=1)) for k in ('px','py','pz')]).astype(float)
    ke=col(ak.flatten(energy[select],axis=1)).astype(float)-MP
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(ke)):
        raise ValueError('nonfinite selected proton four-vector')
    total=np.column_stack([np.bincount(event,weights=p[:,j],minlength=n) for j in range(3)]).astype(float)
    tke=np.bincount(event,weights=ke,minlength=n).astype(float)
    scalarpt=np.bincount(event,weights=norm(transverse(p,z[event])),minlength=n).astype(float)
    mag2=dot(p,p); maximum=np.full(n,-np.inf); np.maximum.at(maximum,event,mag2)
    winners=np.flatnonzero(mag2==maximum[event]); first=np.full(n,len(event),dtype=np.int64)
    np.minimum.at(first,event[winners],winners)
    has=counts>0; lead=np.full((n,3),np.nan); lke=np.full(n,np.nan)
    lead[has]=p[first[has]]; lke[has]=ke[first[has]]
    total[~has]=np.nan; tke[~has]=np.nan; scalarpt[~has]=np.nan
    return counts,lead,lke,total,tke,scalarpt


def stage_values(a,suffix,threshold,z,mu,el,nu,pionless,removal):
    count,lead,lke,total,tke,scalarpt=proton_vectors(a,suffix,threshold,z)
    muT=transverse(mu,z); values={'total_scalar_pt':scalarpt}
    for prefix,p,ke in [('lead',lead,lke),('total',total,tke)]:
        pt=transverse(p,z); imbalance=muT+pt
        values.update({prefix+'_pt':norm(pt),prefix+'_pl':dot(p,z),prefix+'_pz':p[:,2],
            prefix+'_p':norm(p),prefix+'_ke':ke,prefix+'_dpt':norm(imbalance),
            prefix+'_dalpha':angle(-muT,imbalance),prefix+'_dphi':angle(-muT,pt),
            prefix+'_dptx':dot(np.cross(z,unit(muT)),imbalance),
            prefix+'_dpty':dot(-unit(muT),imbalance)})
        # Calorimetric GKI: MicroBooNE Eq. 5-10, 13-14 (arXiv:2310.06082).
        # Leading/multiproton generalization uses fixed B, NOT a detector-level selection.
        for variant,pnu in [('cal',(el+ke+removal)[:,None]*z),('true',nu)]:
            q=pnu-mu; missing=mu+p-pnu; para=dot(missing,unit(q))
            gki={'pl':dot(missing,z),'pn':norm(missing),'alpha3d':angle(q,missing),
                 'phi3d':angle(q,p),'pnpar':para,'pnperp':norm(missing-para[:,None]*unit(q))}
            for k,v in gki.items():
                # Stage-specific zero-pion eligibility. No-proton bin overrides undefined.
                v=np.where(pionless & (count>0),v,np.nan)
                values[f'{prefix}_{variant}_{k}']=v
    return values,count==0


def accumulate(out,a,flavour,thresholds,removal):
    nu_pdg=col(a['neu']); cc=col(a['cc']).astype(bool); nc=col(a['nc']).astype(bool)
    weights=col(a['wght']); target=col(a['tgt'])
    if np.any(nu_pdg!=FLAVOURS[flavour]) or np.any(cc&nc): raise ValueError('flavour/current flags inconsistent')
    if np.any(~np.isfinite(weights)): raise ValueError('nonfinite weights')
    selected=cc & (target==1000180400)
    add(out,'audit',[len(a),selected.sum(),(weights!=1).sum(),(weights[selected]!=1).sum()])
    a=a[selected]
    nu=np.column_stack([col(a[k]) for k in ('pxv','pyv','pzv')]); z=unit(nu)
    mu=np.column_stack([col(a[k]) for k in ('pxl','pyl','pzl')]); el=col(a['El'])
    if np.any(~np.isfinite(z)) or np.any(~np.isfinite(mu)) or np.any(~np.isfinite(el)):
        raise ValueError('invalid selected neutrino/muon four-vector')
    mu_values={'mu_pt':norm(transverse(mu,z)),'mu_pl':dot(mu,z),'mu_pz':mu[:,2]}
    # Reuse stage values when multiple threshold sets have identical stage requirements.
    stage_cache={}
    for th in thresholds:
        p1,p2,pi1,pi2=THRESHOLDS[th]
        stages=[]
        for suffix,p,pi in [('i',p1,pi1),('f',p2,pi2)]:
            key=(suffix,p,pi)
            if key not in stage_cache:
                counts=multiplicities(a['pdg'+suffix],a['E'+suffix],p,pi)
                cats=categories(counts)['combined']; zero=cats<5
                vals,missing=stage_values(a,suffix,p,z,mu,el,nu,zero,removal)
                if np.any(missing != (counts[:,0]==0)): raise ValueError('proton multiplicity mismatch')
                stage_cache[key]=(cats,vals,missing)
            stages.append(stage_cache[key])
        (i,pre,miss_i),(j,post,miss_j)=stages
        cohorts={'all':np.ones(len(a),bool),'pre0pi':i<5,'post0pi':j<5,'stable1p0pi':(i==1)&(j==1)}
        add(out,f'{th}/topology',np.bincount(i*9+j,minlength=81).reshape(9,9))
        for name,v in mu_values.items():
            e=VARIABLES[name][2]; nb=size_for(e); b=bins(v,e)
            add(out,f'{th}/muon/{name}',np.bincount((i*9+j)*nb+b,minlength=81*nb).reshape(9,9,nb))
        for c,sel in cohorts.items(): add(out,f'{th}/{c}/n',[sel.sum()])
        for name in HAD_VARS:
            e=VARIABLES[name][2]; nb=size_for(e)
            x,y=pre[name],post[name]; bx,by=bins(x,e,miss_i),bins(y,e,miss_j)
            valid=np.isfinite(x)&np.isfinite(y)&~miss_i&~miss_j
            delta=y[valid]-x[valid]; bs=bins(delta,shift_edges(name)); ns=size_for(shift_edges(name))
            for c,sel in cohorts.items():
                key=f'{th}/{c}/{name}'; mask=sel[valid]; ib=bx[valid][mask]; d=delta[mask]
                add(out,key+'/matrix',np.bincount((bx*nb+by)[sel],minlength=nb*nb).reshape(nb,nb))
                add(out,key+'/shift',np.bincount(bs[mask],minlength=ns))
                add(out,key+'/shift_n',np.bincount(ib,minlength=nb))
                add(out,key+'/shift_sum',np.bincount(ib,weights=d,minlength=nb).astype(float))
                add(out,key+'/shift_sum2',np.bincount(ib,weights=d*d,minlength=nb).astype(float))


def validate(data,thresholds):
    for th in thresholds:
        top=data[f'{th}/topology']; n=int(data['audit'][1]); assert top.sum()==n
        for name in MU_VARS:
            assert np.array_equal(data[f'{th}/muon/{name}'].sum(axis=2),top)
        expected={'all':n,'pre0pi':top[:5].sum(),'post0pi':top[:,:5].sum(),'stable1p0pi':top[1,1]}
        for c,num in expected.items():
            assert data[f'{th}/{c}/n'][0]==num
            for name in HAD_VARS:
                key=f'{th}/{c}/{name}'; mat=data[key+'/matrix']; assert mat.sum()==num
                assert data[key+'/shift'].sum()==data[key+'/shift_n'].sum()<=num
                assert np.array_equal(mat[2:,2:].sum(axis=1),data[key+'/shift_n'][2:])
    return True


def process_file(task):
    path,flavour,out,thresholds,removal,step,force=task
    path=Path(path)
    try:
        st=path.stat()
        signature=[VERSION,str(path.resolve()),st.st_size,st.st_mtime_ns,flavour,list(thresholds),removal]
        key=hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
        cache=Path(out)/'file_cache'/f'{key}.npz'
        if cache.exists() and not force:
            d=load_npz(cache); validate(d,thresholds)
            return dict(status='ok',path=str(path),cache=str(cache),entries=int(d['audit'][0]),cached=True)
        data={}
        with uproot.open(path) as f:
            tree=f['gst']; entries=int(tree.num_entries)
            missing=set(BRANCHES)-set(tree.keys())
            if missing: raise ValueError(f'missing branches: {sorted(missing)}')
            if entries<=0 or (flavour=='numu' and entries!=EXPECTED_ENTRIES[flavour]):
                raise ValueError(f'unexpected latest GST entries: {entries}')
            for a in tree.iterate(BRANCHES,step_size=step,library='ak'):
                accumulate(data,a,flavour,thresholds,removal)
        if int(data['audit'][0])!=entries: raise ValueError('read entry count mismatch')
        validate(data,thresholds); save_npz(cache,data)
        return dict(status='ok',path=str(path),cache=str(cache),entries=entries,cached=False)
    except Exception as exc:
        return dict(status='error',path=str(path),entries=0,error=repr(exc))


def choose_files(base,models,flavours,max_files,common_jobs,topology_run):
    if topology_run is not None:
        # Exact successfully processed file paths from notebook 09, not a new discovery.
        folder=Path(topology_run); rows=json.loads((folder/'gst_manifest.json').read_text())
        sel=json.loads((folder/'gst_selection.json').read_text()); chosen={}
        for m in models:
            for f in flavours:
                r=[r for r in rows if r['model']==m and r['flavour']==f]
                expected=(len(sel['selected_common_numu_jobs']) if f=='numu' and sel['common_jobs'] else EXPECTED_FILES[f])
                if sel['max_files'] is not None: expected=min(expected,sel['max_files'])
                if len(r)!=expected or any(x['status']!='ok' for x in r): raise ValueError(f'incomplete topology manifest {m}/{f}')
                paths=[Path(x['path']) for x in r]
                if len(set(paths))!=len(paths): raise ValueError('duplicate topology input files')
                chosen[m,f]=paths[:max_files]
        return chosen
    samples=discover(base,'gst'); chosen={}
    common=common_gst_jobs(samples,models) if common_jobs and 'numu' in flavours else None
    for m in models:
        for f in flavours:
            paths=samples[m,f]
            if common is not None and f=='numu':
                jobs=gst_job_map(paths); paths=[jobs[j] for j in common]; expected=len(common)
            else: expected=EXPECTED_FILES[f]
            if len({p.parent for p in paths})!=len(paths): raise ValueError(f'ambiguous GST files: {m}/{f}')
            if len(paths)<min(expected,max_files or expected) or len(paths)>expected: raise ValueError(f'incomplete/ambiguous sample {m}/{f}: {len(paths)}/{expected}')
            chosen[m,f]=paths[:max_files]
    return chosen


def run(base=BASE,models=None,flavours=('numu',),max_files=1,outdir='neutrino_outputs/kinematics_test',
        thresholds=DEFAULT_THRESHOLDS,removal_mev=30.9,step_size='50 MB',workers=1,force=False,
        common_jobs=True,topology_run=None):
    models=list(models or MODELS); flavours=list(flavours); thresholds=tuple(dict.fromkeys(thresholds))
    if not set(flavours)<= {'numu','numubar'} or not set(thresholds)<=set(THRESHOLDS) or not thresholds:
        raise ValueError('use muon flavours and valid thresholds')
    if len(set(models))!=len(models) or len(set(flavours))!=len(flavours): raise ValueError('duplicate models/flavours')
    if workers<1 or (max_files is not None and max_files<1) or not np.isfinite(removal_mev) or removal_mev<0: raise ValueError('invalid production options')
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    chosen=choose_files(base,models,flavours,max_files,common_jobs,topology_run)
    config=dict(version=VERSION,models=models,flavours=flavours,thresholds=list(thresholds),removal_mev=removal_mev,
        max_files=max_files,common_jobs=common_jobs,topology_run=str(topology_run) if topology_run else None,
        samples={f'{m}/{f}':[str(p) for p in paths] for (m,f),paths in chosen.items()},
        edges={k:v[2].tolist() for k,v in VARIABLES.items()})
    # Do not mix settings or input selections in a production directory.
    conf=out/'kin_selection.json'
    if conf.exists() and json.loads(conf.read_text())!=config: raise ValueError('different production configuration: choose a new --out directory')
    save_json(conf,config); manifest=[]; completed=[]
    save_json(out/'kin_manifest.json',dict(status='running',files=[],completed=[]))
    executor=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    try:
        for (m,f),paths in chosen.items():
            tasks=[(p,f,out,thresholds,removal_mev/1000,step_size,force) for p in paths]
            print(f'{m} {f}: {len(tasks)} files',flush=True); aggregate={}; failures=0
            iterator=executor.map(process_file,tasks) if executor else map(process_file,tasks)
            for k,r in enumerate(iterator,1):
                r.update(model=m,flavour=f); manifest.append(r)
                if r['status']=='ok':
                    for key,v in load_npz(r['cache']).items(): add(aggregate,key,v)
                    print(f'  {k}/{len(tasks)} {Path(r["path"]).parent.name}/{Path(r["path"]).name}: {r["entries"]:,}'+(' cached' if r['cached'] else ''),flush=True)
                else:
                    failures+=1; print(f'  ERROR {r["path"]}: {r["error"]}',flush=True)
            if failures==0 and tasks:
                validate(aggregate,thresholds); save_npz(out/f'kin_{m}_{f}.npz',aggregate); completed.append(f'{m}/{f}')
                print(f'  CC Ar events: {aggregate["audit"][1]:,}; nonunit selected weights: {aggregate["audit"][3]:,}',flush=True)
            save_json(out/'kin_manifest.json',dict(status='running',files=manifest,completed=completed))
    finally:
        if executor: executor.shutdown()
    status='complete' if len(completed)==len(chosen) else 'incomplete'
    save_json(out/'kin_manifest.json',dict(status=status,files=manifest,completed=completed))
    if status!='complete': raise RuntimeError('Incomplete production; inspect manifest/log and rerun same command to resume')
    return load_results(out)


def load_results(outdir):
    out=Path(outdir); config=json.loads((out/'kin_selection.json').read_text()); manifest=json.loads((out/'kin_manifest.json').read_text())
    if config['version']!=VERSION or config['edges']!={k:v[2].tolist() for k,v in VARIABLES.items()}: raise ValueError('cache schema differs from code')
    if manifest['status']!='complete': raise ValueError('production incomplete; do not plot stale aggregates')
    results={}
    for m in config['models']:
        for f in config['flavours']:
            expected=config['samples'][f'{m}/{f}']; r=[r for r in manifest['files'] if r['model']==m and r['flavour']==f]
            if f'{m}/{f}' not in manifest['completed'] or [x['path'] for x in r]!=expected or any(x['status']!='ok' for x in r): raise ValueError(f'incomplete sample {m}/{f}')
            d=load_npz(out/f'kin_{m}_{f}.npz'); validate(d,config['thresholds'])
            if d['audit'][0]!=sum(x['entries'] for x in r): raise ValueError('aggregate entry mismatch')
            results[m,f]=d
    if any(d['audit'][3] for d in results.values()):
        print('WARNING: non-unit CC weights exist; all kinematic probabilities are unweighted counts.',flush=True)
    return results,config


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base',default=str(BASE)); p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS)); p.add_argument('--flavours',nargs='+',choices=['numu','numubar'],default=['numu'])
    p.add_argument('--max-files',type=int,default=1); p.add_argument('--all-files',action='store_true'); p.add_argument('--out',default='neutrino_outputs/kinematics_test'); p.add_argument('--thresholds',nargs='+',choices=list(THRESHOLDS),default=list(DEFAULT_THRESHOLDS)); p.add_argument('--removal-energy-mev',type=float,default=30.9); p.add_argument('--step-size',default='50 MB'); p.add_argument('--workers',type=int,default=1); p.add_argument('--force',action='store_true'); p.add_argument('--no-common-jobs',action='store_true'); p.add_argument('--topology-run',help='Use exact input paths from completed notebook 09 GST manifest')
    a=p.parse_args(); run(a.base,a.models,a.flavours,None if a.all_files else a.max_files,a.out,a.thresholds,a.removal_energy_mev,a.step_size,a.workers,a.force,not a.no_common_jobs,a.topology_run)
if __name__=='__main__': main()
