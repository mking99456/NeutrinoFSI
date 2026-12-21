"""Chunked GENIE GST / NUISANCE topology migration. Energies in GeV.
GST is the reference; NUISANCE vertex counts require initial-state subtraction.
"""
from pathlib import Path
from collections import defaultdict
import hashlib, json, re
import numpy as np
import awkward as ak
import uproot

BASE = Path('/exp/sbnd/data/users/kplows/genie_comparisons/sungbin')
MODELS = dict(zip(('hA2018','hN2018','INCLv5','G4BertCasc','hA2025','hN2025'),
                  (f'AR25_20{x}_01_002' for x in 'ijklmn')))
FLAVOURS = {'numu':14,'numubar':-14,'nue':12,'nuebar':-12}
EXPECTED_FILES = dict(numu=100,numubar=1,nue=1,nuebar=1)
EXPECTED_ENTRIES = dict(numu=200000,numubar=192000,nue=145000,nuebar=4890)
PDGS = (2212,2112,211,-211,111)
MASSES = (0.938272088,0.939565421,0.13957039,0.13957039,0.1349768)
# (pre proton, post proton, pre charged pion, post charged pion) in GeV.
THRESHOLDS = {'inclusive':(0,0,0,0),'p30_both':(.03,.03,0,0),
              'p50_both':(.05,.05,0,0),'p50_post':(0,.05,0,0),
              'p50_pi50_both':(.05,.05,.05,.05)}
ENERGY_EDGES = np.array([0,.2,.4,.6,.8,1,1.25,1.5,2,2.5,3,4,5,10,np.inf])
LABELS = {'pion':['0π','1π+','1π−','1π0','≥2π'],
          'proton':['0','1','2','3','≥4'], 'neutron':['0','1','2','3','≥4'],
          'combined':['0p0π','1p0π','2p0π','3p0π','≥4p0π','Xp1π+','Xp1π−','Xp1π0','Xp≥2π']}
GST_MODES = {'QE':'qel','MEC':'mec','RES':'res','DIS':'dis','COH':'coh','DFR':'dfr'}
GST_BRANCHES = ['neu','tgt','cc','nc','Ev','Q2','W','wght','pdgi','Ei','pdgf','Ef',
                *GST_MODES.values(),'nip','nin','nipip','nipim','nipi0','nfp','nfn','nfpip','nfpim','nfpi0']
FLAT_BRANCHES = ['PDGnu','tgt','cc','flagCCINC','flagNCINC','Enu_true','Q2','W','Weight','Mode',
                 'pdg','E','pdg_vert','E_vert','px_vert','py_vert','pz_vert',
                 'pdg_init','E_init','px_init','py_init','pz_init']

def discover(base=BASE, source='gst'):
    result = {}
    for model,tune in MODELS.items():
        for flavour in FLAVOURS:
            folder = Path(base)/tune/flavour
            if source == 'flat':
                paths = list(folder.glob('*.flat.root'))
            else:
                paths = list(folder.glob('*/gntp.*.gst.root')) + list(folder.glob('gntp.*.gst.root'))
            def job_key(p):
                if source == 'gst' and p.parent.name.isdigit(): return (0,int(p.parent.name),str(p))
                m = re.search(r'-(\d+)(?:-|\.)',p.name)
                return (0,int(m.group(1)),str(p)) if m else (1,0,str(p))
            result[model,flavour] = sorted(set(paths),key=job_key)
    return result

def gst_job_map(paths):
    """Map numeric parent directory to a single GST file; reject ambiguous jobs."""
    jobs = {}
    for path in paths:
        path = Path(path)
        if not path.parent.name.isdigit():
            raise ValueError(f'cannot infer numeric GST job ID from {path}')
        job = int(path.parent.name)
        if job in jobs:
            raise ValueError(f'multiple GST files for job {job}: {jobs[job]}, {path}')
        jobs[job] = path
    return jobs


def common_gst_jobs(samples, models):
    """Intersect expected numu job IDs across selected models, without assuming paired events."""
    models = list(models)
    if not models:
        raise ValueError('no models selected')
    jobsets = [set(gst_job_map(samples[m, 'numu'])) for m in models]
    common = sorted(set.intersection(*jobsets) & set(range(EXPECTED_FILES['numu'])))
    if not common:
        raise ValueError('no common expected numu GST job IDs')
    return common

def audit_file(path,source):
    name = 'gst' if source=='gst' else 'FlatTree_VARS'
    with uproot.open(path) as f:
        tree = f[name] # latest cycle only
        cycles = {k: int(f[k].num_entries) for k in f.keys(cycle=True)
                  if k.split(';')[0]==name}
        required = GST_BRANCHES if source=='gst' else FLAT_BRANCHES
        missing = sorted(set(required)-set(tree.keys()))
        if missing: raise ValueError(f'missing branches: {missing}')
        if tree.num_entries<=0: raise ValueError('empty tree')
        return {'entries':int(tree.num_entries),'cycles':cycles}

def npcol(a): return ak.to_numpy(a)

def multiplicities(pdg,energy,pt=0,pit=0):
    """Zero threshold means no KE cut, including off-shell primary hadrons."""
    cols=[]
    for code,mass,threshold in zip(PDGS,MASSES,(pt,0,pit,pit,0)):
        mask = pdg==code
        if threshold>0: mask = mask & (energy-mass >= threshold)
        cols.append(npcol(ak.sum(mask,axis=1)))
    return np.stack(cols,axis=1).astype(np.int64)

def vertex_outgoing(a):
    """Candidate flat pre-FSI collection: remove vertex hadrons matching initial 4-vectors.
    Deliberately fail if one initial hadron matches more than one vertex hadron.
    Compare with GST before interpreting results. Matching is not a status/ancestry tag.
    """
    v=ak.zip({'pdg':a['pdg_vert'],'E':a['E_vert'],**{k:a[k+'_vert'] for k in ('px','py','pz')}})
    i=ak.zip({'pdg':a['pdg_init'],'E':a['E_init'],**{k:a[k+'_init'] for k in ('px','py','pz')}})
    v=v[(v.pdg==2212)|(v.pdg==2112)|(abs(v.pdg)==211)|(v.pdg==111)]
    i=i[(i.pdg==2212)|(i.pdg==2112)|(abs(i.pdg)==211)|(i.pdg==111)]
    pairs=ak.cartesian({'i':i,'v':v},axis=1,nested=True)
    match=pairs.i.pdg==pairs.v.pdg
    for k in ('E','px','py','pz'):
        match=match & (abs(pairs.i[k]-pairs.v[k])<1e-6)
    if bool(ak.any(ak.sum(match,axis=2)>1)):
        raise ValueError('ambiguous initial/vertex hadron matching')
    # Build reverse Cartesian product to preserve vertex lengths for empty initial collections.
    pairs=ak.cartesian({'v':v,'i':i},axis=1,nested=True)
    match=pairs.i.pdg==pairs.v.pdg
    for k in ('E','px','py','pz'):
        match=match & (abs(pairs.i[k]-pairs.v[k])<1e-6)
    v=v[~ak.any(match,axis=2)]
    return v.pdg,v.E

def unpack(a,source):
    if source=='gst':
        mode=np.full(len(a),'Other',dtype='U24')
        flags=np.stack([npcol(a[b]).astype(bool) for b in GST_MODES.values()],axis=1)
        for j,k in enumerate(GST_MODES): mode[flags[:,j]]=k
        mode[flags.sum(axis=1)>1]='Multiple'
        return (a['pdgi'],a['Ei'],a['pdgf'],a['Ef'],npcol(a['neu']),npcol(a['tgt']),
                npcol(a['cc']).astype(bool),npcol(a['nc']).astype(bool),npcol(a['Ev']),
                npcol(a['wght']).astype(float),mode)
    pre,pe=vertex_outgoing(a)
    return (pre,pe,a['pdg'],a['E'],npcol(a['PDGnu']),npcol(a['tgt']),
            npcol(a['flagCCINC']).astype(bool),npcol(a['flagNCINC']).astype(bool),npcol(a['Enu_true']),
            npcol(a['Weight']).astype(float),np.array([f'Mode_{m}' for m in npcol(a['Mode'])]))

def categories(counts):
    p,n,pp,pm,p0=counts.T
    total=pp+pm+p0
    pi=np.where(total==0,0,np.where(total>=2,4,np.where(pp==1,1,np.where(pm==1,2,3))))
    return {'pion':pi,'proton':np.minimum(p,4),'neutron':np.minimum(n,4),
            'combined':np.where(pi==0,np.minimum(p,4),4+pi)}

def matrix(i,j,n,weights=None):
    return np.bincount(n*i+j,weights=weights,minlength=n*n).reshape(n,n)

def add(out,key,values):
    if key in out: out[key]+=values
    else: out[key]=values.copy()

def accumulate(out,a,source,flavour):
    pre,pe,post,fe,nu,tgt,cc,nc,enu,w,mode=unpack(a,source)
    if not np.all(np.isfinite(w)): raise ValueError('nonfinite event weights')
    if not np.all(nu==FLAVOURS[flavour]): raise ValueError('unexpected neutrino PDG in sample')
    if np.any(cc&nc): raise ValueError('both CC and NC flags set')
    selected=(tgt==1000180400)&(cc|nc)
    add(out,'audit',np.array([len(nu),selected.sum(),(tgt!=1000180400).sum(),((tgt==1000180400)&~(cc|nc)).sum(),(w<0).sum(),(w!=1).sum()],dtype=np.int64))
    if source=='gst':
        # The scalar counters may use different particle conventions; report differences, not silently override.
        diffs=[]
        for pdg,e,branches in [(pre,pe,['nip','nin','nipip','nipim','nipi0']),(post,fe,['nfp','nfn','nfpip','nfpim','nfpi0'])]:
            ref=np.stack([npcol(a[b]) for b in branches],axis=1)
            diffs.extend(np.sum((multiplicities(pdg,e)!=ref)&selected[:,None],axis=0))
        add(out,'gst_counter_mismatches',np.array(diffs))
    for threshold,(p1,p2,pi1,pi2) in THRESHOLDS.items():
        c1,c2=multiplicities(pre,pe,p1,pi1),multiplicities(post,fe,p2,pi2)
        ca,cb=categories(c1),categories(c2)
        for current,mask in [('CC',selected&cc),('NC',selected&nc)]:
            root=f'{threshold}/{current}'
            for typ in LABELS:
                i,j=ca[typ][mask],cb[typ][mask]; size=len(LABELS[typ])
                for stat,weights in [('count',None),('sumw',w[mask]),('sumw2',w[mask]**2)]:
                    add(out,f'{root}/{typ}/{stat}',matrix(i,j,size,weights))
            for stage,c in [('pre',c1),('post',c2)]:
                add(out,f'{root}/pn_{stage}/count',matrix(np.minimum(c[mask,0],4),np.minimum(c[mask,1],4),5))
            # Combined mode and energy matrices (unweighted + weighted + squared weights).
            for m in np.unique(mode[mask]):
                sel=mask&(mode==m)
                for stat,ww in [('count',None),('sumw',w[sel]),('sumw2',w[sel]**2)]:
                    add(out,f'{root}/mode/{m}/{stat}',matrix(ca['combined'][sel],cb['combined'][sel],9,ww))
            eb=np.searchsorted(ENERGY_EDGES,enu,side='right')-1
            valid=mask&np.isfinite(enu)&(eb>=0)&(eb<len(ENERGY_EDGES)-1)
            idx=(eb[valid]*81+ca['combined'][valid]*9+cb['combined'][valid])
            for stat,ww in [('count',None),('sumw',w[valid]),('sumw2',w[valid]**2)]:
                add(out,f'{root}/energy/{stat}',np.bincount(idx,weights=ww,minlength=(len(ENERGY_EDGES)-1)*81).reshape(-1,9,9))
            add(out,f'{root}/energy_invalid',np.array([np.sum(mask&~valid)]))

def cache_path(path,source,flavour,outdir):
    st=path.stat()
    config={'version':1,'file':str(path.resolve()),'size':st.st_size,'mtime':st.st_mtime_ns,
            'source':source,'flavour':flavour,'thresholds':THRESHOLDS,'energy':ENERGY_EDGES.tolist()}
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:24]
    return Path(outdir)/'cache'/source/f'{key}.npz'

def process_file(path,source,flavour,outdir,step_size='50 MB',force=False):
    path=Path(path); cache=cache_path(path,source,flavour,outdir)
    info=audit_file(path,source)
    if cache.exists() and not force:
        with np.load(cache,allow_pickle=False) as f: out={k:f[k] for k in f.files}
    else:
        out={}
        branches=GST_BRANCHES if source=='gst' else FLAT_BRANCHES
        with uproot.open(path) as f:
            tree=f['gst' if source=='gst' else 'FlatTree_VARS']
            for a in tree.iterate(branches,step_size=step_size,library='ak'):
                accumulate(out,a,source,flavour)
        if out['audit'][0]!=info['entries']: raise ValueError('entry count does not close')
        for th in THRESHOLDS:
            total=sum(out[f'{th}/{c}/combined/count'].sum() for c in ('CC','NC'))
            if total!=out['audit'][1]: raise ValueError('matrix does not close')
        cache.parent.mkdir(parents=True,exist_ok=True)
        temp=cache.with_suffix('.tmp.npz'); np.savez_compressed(temp,**out); temp.replace(cache)
    return out,info

def run(base=BASE,source='gst',models=None,flavours=('numu',),max_files=1,outdir='neutrino_outputs/validation',step_size='50 MB',force=False,strict=True,common_jobs=False):
    """Serial, resumable per-file cache. Common-job subset is explicit and GST numu only."""
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    samples=discover(base,source); manifest=[]; results={}
    models=list(models or MODELS)
    if common_jobs and source!='gst': raise ValueError('common_jobs is GST only')
    if max_files is not None and max_files<1: raise ValueError('max_files must be positive')
    common=common_gst_jobs(samples,models) if common_jobs and 'numu' in flavours else None
    if common is not None:
        print(f'Common GST numu jobs: {len(common)}; IDs excluded: {sorted(set(range(EXPECTED_FILES["numu"]))-set(common))}',flush=True)
        common=common[:max_files]
    for model in models:
        for flavour in flavours:
            files=samples[model,flavour]
            if common is not None and flavour=='numu':
                jobs=gst_job_map(files); chosen=[jobs[j] for j in common]; limit=len(common)
            else:
                limit=EXPECTED_FILES[flavour] if max_files is None else min(max_files,EXPECTED_FILES[flavour]); chosen=files[:max_files]
            print(f'{model} {flavour}: {len(chosen)}/{len(files)} files',flush=True)
            aggregate={}; good=0; bad=0
            if not chosen:
                manifest.append(dict(model=model,flavour=flavour,status='missing',path='',entries=0)); continue
            # More than one GST per job directory or excess flat files must be investigated, not summed.
            if len(files)>EXPECTED_FILES[flavour] or (source=='gst' and len({p.parent for p in files})<len(files)):
                manifest.append(dict(model=model,flavour=flavour,status='ambiguous_files',path='',entries=0)); continue
            for i,path in enumerate(chosen,1):
                try:
                    data,info=process_file(path,source,flavour,outdir,step_size,force)
                    expected=EXPECTED_ENTRIES[flavour]
                    if flavour=='numu' and info['entries']!=expected:
                        raise ValueError(f"latest cycle entries {info['entries']} != expected {expected}")
                    if flavour!='numu' and info['entries']!=expected:
                        print(f'  WARNING expected approximately {expected:,} events',flush=True)
                    for k,v in data.items(): add(aggregate,k,v)
                    good+=1; manifest.append(dict(model=model,flavour=flavour,status='ok',path=str(path),**info))
                    print(f'  [{i}/{len(chosen)}] {path.name}: {info["entries"]:,}',flush=True)
                except Exception as e:
                    bad+=1; manifest.append(dict(model=model,flavour=flavour,status='error',path=str(path),entries=0,error=repr(e)))
                    print(f'  ERROR {path}: {e}',flush=True)
            if good and (not strict or (bad==0 and good==limit)):
                results[model,flavour]=aggregate
                name=outdir/f'{source}_{model}_{flavour}.npz'; np.savez_compressed(name,**aggregate)
            else: print('  Incomplete sample: excluded from comparisons.',flush=True)
    (outdir/f'{source}_manifest.json').write_text(json.dumps(manifest,indent=2))
    (outdir/f'{source}_selection.json').write_text(json.dumps(dict(models=models,flavours=list(flavours),max_files=max_files,common_jobs=common_jobs,selected_common_numu_jobs=common,strict=strict),indent=2))
    return results,manifest

def normalize(m,kind='row'):
    m=np.asarray(m,dtype=float)
    if kind=='count': return m
    den={'row':lambda:m.sum(axis=1,keepdims=True),'column':lambda:m.sum(axis=0,keepdims=True),'global':lambda:m.sum()}[kind]()
    return np.divide(m,den,out=np.full_like(m,np.nan),where=den!=0)*100
