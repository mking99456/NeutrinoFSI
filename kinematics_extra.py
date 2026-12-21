"""Supplementary event-aligned KE and hA mechanism histograms; do not modify analysis.py."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, json, random, subprocess, tempfile
import numpy as np
import awkward as ak
import uproot
import analysis as ana

HA = ('hA2018', 'hA2025')
THRESHOLDS = (0, 5)
EDGES2 = np.arange(0., 3000.1, 10.)
PAIRS = {'lead_p_vs_visible': ('visible_ke','lead_p_ke'),
         'lead_p_vs_tot_pn': ('tot_pn_ke','lead_p_ke'),
         'tot_n_vs_tot_p': ('tot_p_ke','tot_n_ke'),
         'lead_p_vs_tot_had': ('tot_had_ke','lead_p_ke'),
         'visible_vs_tot_had': ('tot_had_ke','visible_ke'),
         'tot_n_vs_tot_had': ('tot_had_ke','tot_n_ke'),
         'nucleon_mult_vs_tot_had': ('tot_had_ke','nucleon_mult')}
MULT_EDGES = np.arange(-0.5, 60.6, 1.)
HAD_EDGES = np.arange(0., 3000.1, 5.)

def pair_edges(pair):
    if pair == 'nucleon_mult_vs_tot_had': return ana.EDGES, MULT_EDGES
    if PAIRS[pair][0] == 'tot_had_ke': return HAD_EDGES, EDGES2
    return EDGES2, EDGES2
TAG_NAMES = {0:'Unknown',1:'QD',2:'MN'}
STATUS = {0:'ok',1:'ghep_read_error',2:'event_id_mismatch',3:'no_ghep_abs_flag',4:'invalid_ancestry',5:'entry_count_mismatch',6:'missing_or_ambiguous_pair',7:'missing_or_invalid_iev',8:'root_output_missing_or_invalid',9:'stable_pn_count_mismatch',10:'tagging_disabled'}


def aligned_kinematics(c,t):
    """Same KE sums as analysis.kinematics, but leading values retain event alignment."""
    # Reuse the exact existing sum implementation. Its compressed leading arrays
    # are intentionally replaced below, never zipped to the inclusive arrays.
    vals=ana.kinematics(c,t)
    eligible={k:np.ones(len(vals['visible_ke']),dtype=bool) for k in vals}
    for species,obs in [('p','lead_p_ke'),('n','lead_n_ke')]:
        mask=c[species] & ((c['ke']>t) if t else ak.ones_like(c['ke'],dtype=bool))
        eligible[obs]=ana.count(mask)>0
        vals[obs]=ak.to_numpy(ak.fill_none(ak.max(c['ke'][mask],axis=1,mask_identity=True),np.nan))
    passed=(c['ke']>t) if t else ak.ones_like(c['ke'],dtype=bool)
    vals['nucleon_mult']=ana.count((c['p']|c['n'])&passed)
    eligible['nucleon_mult']=np.ones(len(vals['nucleon_mult']),dtype=bool)
    return vals,eligible


def input_chunks(path,step,event_id_branch):
    """Catch ROOT input errors at the reader boundary, not physics-code errors."""
    try:
        with uproot.open(path) as f:
            t=ana.checked_tree(f); expected=int(t.num_entries)
            has_id=event_id_branch in t.keys()
            seen=0
            for a in t.iterate(ana.BRANCHES+([event_id_branch] if has_id else []),step_size=step,library='ak'):
                seen+=len(a)
                yield a,has_id
            if seen!=expected: raise ValueError(f'Read {seen}/{expected} entries')
    except Exception as exc:
        raise ana.InputFileError(f'{type(exc).__name__}: {exc}') from exc


def one_file(path,step,event_id_branch):
    """Read and validate the whole ginuke file before committing any results."""
    lists=defaultdict(list); seen=0
    for a,has_id in input_chunks(path,step,event_id_branch):
        m=ak.to_numpy(a['probe_fsi']==5); indices=np.flatnonzero(m)
        if len(indices):
            b=a[m]
            try: p,e=ana.particles(b)
            except ValueError as exc: raise ana.InputFileError(f'Invalid particle arrays: {exc}') from exc
            c=ana.classify_particles(p,e)
            lists['entry'].append(seen+indices)
            if has_id:
                ids=ak.to_numpy(b[event_id_branch]); valid=(ids.ndim==1 and np.issubdtype(ids.dtype,np.integer) and not np.ma.isMaskedArray(ids))
                lists['iev'].append(ids.astype(np.int64) if valid else np.full(len(b),-1,dtype=np.int64))
            else: lists['iev'].append(np.full(len(b),-1,dtype=np.int64))
            lists['np'].append(ana.count(c['p'])); lists['nn'].append(ana.count(c['n']))
            for thr in THRESHOLDS:
                vals,eligible=aligned_kinematics(c,thr)
                for obs,v in vals.items():
                    lists[f'{thr}_{obs}'].append(v)
                    lists[f'eligible_{thr}_{obs}'].append(eligible[obs])
        seen+=len(a)
    data={k:np.concatenate(v) for k,v in lists.items()}
    for k in ('entry','iev','np','nn'): data.setdefault(k,np.empty(0,dtype=np.int64))
    for thr in THRESHOLDS:
        for obs in (*ana.OBS,'nucleon_mult'):
            data.setdefault(f'{thr}_{obs}',np.empty(0,dtype=float))
            data.setdefault(f'eligible_{thr}_{obs}',np.empty(0,dtype=bool))
    return seen,data


def init_group():
    counts={}; flow={}
    for thr in THRESHOLDS:
        for obs in ana.OBS:
            key=f'{thr}_{obs}'; counts[key]=np.zeros(len(ana.EDGES)-1,dtype=np.int64)
        for pair in PAIRS:
            key=f'{thr}_2d_{pair}'; xedges,yedges=pair_edges(pair); counts[key]=np.zeros((len(xedges)-1,len(yedges)-1),dtype=np.int64)
    for k in counts: flow[k]=dict(entries=0,missing=0,nonfinite=0,out_of_range=0)
    return counts,flow


def fill(group,data,select):
    if not np.any(select): return
    counts,flows=group
    for thr in THRESHOLDS:
        definitions={f'{thr}_{o}':(o,) for o in ana.OBS}
        definitions.update({f'{thr}_2d_{k}':v for k,v in PAIRS.items()})
        for key,obs in definitions.items():
            vals=[data[f'{thr}_{o}'] for o in obs]
            eligible=select.copy()
            for o in obs: eligible &= data[f'eligible_{thr}_{o}']
            finite=eligible.copy()
            for v in vals: finite &= np.isfinite(v)
            edges=(ana.EDGES,) if len(obs)==1 else pair_edges(key.split('_2d_',1)[1])
            inside=finite.copy()
            for v,ed in zip(vals,edges): inside &= (v>=ed[0])&(v<=ed[-1])
            if len(obs)==1: h=np.histogram(vals[0][inside],bins=edges[0])[0]
            else: h=np.histogram2d(vals[0][inside],vals[1][inside],bins=edges)[0].astype(np.int64)
            counts[key]+=h
            fl=flows[key]; fl['entries']+=int(select.sum()); fl['missing']+=int(select.sum()-eligible.sum())
            fl['nonfinite']+=int(eligible.sum()-finite.sum()); fl['out_of_range']+=int(finite.sum()-inside.sum())


def canonical(path,kind):
    name=Path(path).name
    suffixes=('.ginuke.root',) if kind=='ginuke' else ('.0.ghep.root','.ghep.root')
    for s in suffixes:
        if name.endswith(s): return name[:-len(s)]
    raise ValueError(name)


class MissingSourceSample(Exception):
    """Requested generator-energy pair has no completed source output."""


def source_paths(model,energy,source):
    if not Path(source).is_dir():
        raise FileNotFoundError(f'Source directory does not exist: {source}')
    paths=[p for p in Path(source).glob(f'{model}_{energy}*.npz') if not p.name.endswith('.tmp.npz')]
    if not paths: raise MissingSourceSample(f'No source NPZ for {model} {energy} in {source}')
    if len(paths)!=1: raise ValueError(f'Expected exactly one completed source NPZ for {model} {energy}: {paths}')
    with np.load(paths[0],allow_pickle=False) as a: meta=json.loads(a['metadata'].item())
    if meta.get('definition_version')!=2 or meta.get('model')!=model or meta.get('energy')!=energy: raise ValueError(f'Wrong source metadata: {paths[0]}')
    if len(set(meta['files']))!=len(meta['files']): raise ValueError('Duplicate source file paths')
    return sorted(meta['files'])


def atomic_npz(path,**kw):
    tmp=path.with_name(path.name+'.tmp.npz'); np.savez_compressed(tmp,**kw); tmp.replace(path)


def load_tags(path,data):
    n=len(data['entry']); status=np.full(n,8,dtype=np.int8); tags=np.zeros(n,dtype=np.int8)
    actual=np.full(n,-1,dtype=np.int64); np_=actual.copy(); nn=actual.copy()
    if not path.exists(): return tags,status,actual,np_,nn
    try:
        rows=np.loadtxt(path,dtype=np.int64,ndmin=2)
        if rows.shape!=(n,7) or not np.array_equal(rows[:,0],data['entry']) or not np.array_equal(rows[:,1],data['iev']): raise ValueError('Tag rows/IDs mismatch')
        if not np.all(np.isin(rows[:,4],range(6))): raise ValueError('Invalid status')
        actual=rows[:,2]; np_=rows[:,5]; nn=rows[:,6]; status=rows[:,4].astype(np.int8)
        valid=(status==0)
        if np.any(valid & ((actual!=data['iev'])|(~np.isin(rows[:,3],[1,2])))): raise ValueError('Invalid verified tag')
        # Verify independently with stable p/n counts; mismatches stay Unknown.
        mismatch=valid & ((np_!=data['np'])|(nn!=data['nn']))
        status[mismatch]=9
        tags=np.where(status==0,rows[:,3],0).astype(np.int8)
        return tags,status,actual,np_,nn
    except Exception as exc:
        print(f'Invalid tag table {path}: {exc}',flush=True)
        return np.zeros(n,dtype=np.int8),np.full(n,8,dtype=np.int8),np.full(n,-1,dtype=np.int64),np.full(n,-1,dtype=np.int64),np.full(n,-1,dtype=np.int64)


def index_old_tags(directory, sample):
    """Index by original ginuke path, never by sequential sidecar filename."""
    found={}
    for path in sorted((Path(directory)/'tags'/sample).glob('*.npz')):
        with np.load(path,allow_pickle=False) as a:
            key=str(Path(str(a['ginuke'].item())).resolve())
        if key in found: raise ValueError(f'Duplicate reusable tag sidecars for {key}')
        found[key]=path
    return found


def verified_old_tags(path, data, ghep):
    """Require exact entry/ID/p,n agreement; retry GHEP for nonverified sidecars."""
    if path is None: return None
    with np.load(path,allow_pickle=False) as a:
        if not ghep or str(Path(str(a['ghep'].item())).resolve()) != str(Path(ghep).resolve()): return None
        for old,new in [('entry','entry'),('iev','iev'),('ginuke_np','np'),('ginuke_nn','nn')]:
            if not np.array_equal(a[old],data[new]): return None
        status=a['status']; tags=a['tag']; actual=a['ghep_iev']; np_=a['ghep_np']; nn=a['ghep_nn']
        if not (status.shape==tags.shape==actual.shape==np_.shape==nn.shape==data['entry'].shape): return None
        if not (np.all(status==0) and np.all(np.isin(tags,[1,2])) and np.array_equal(actual,data['iev']) and np.array_equal(np_,data['np']) and np.array_equal(nn,data['nn'])): return None
        return tags,status,actual,np_,nn


def process(model,energy,args):
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    sample=f'{model}_{energy}'; target=out/f'{sample}.npz'
    tagdir=out/'tags'/sample
    if target.exists() and args.skip_existing:
        print(f'SKIP {sample}: existing output {target}',flush=True)
        return
    if target.exists() or tagdir.exists(): raise FileExistsError(f'Existing output for {sample}; use a fresh --out directory or inspect/remove incomplete outputs')
    paths=source_paths(model,energy,args.source) if args.source else ana.files(model,energy,base=args.base)
    n_available=len(paths)
    if args.max_files is not None: paths=sorted(random.Random(args.seed).sample(paths,min(args.max_files,len(paths))))
    do_tags=model in HA and not args.no_ghep
    groups={'All':init_group()}
    if model in HA:
        groups.update({g:init_group() for g in TAG_NAMES.values()}); tagdir.mkdir(parents=True)
    gp=defaultdict(list)
    if do_tags:
        try:
            for p in ana.files(model,energy,'ghep',args.base): gp[canonical(p,'ghep')].append(p)
        except (OSError,ValueError) as exc: print(f'GHEP discovery failed: {exc}',flush=True)
    old_tags=index_old_tags(args.reuse_tags,sample) if do_tags and args.reuse_tags else {}
    reused_files=0
    records=[]; branch_counts=Counter(); status_counts=Counter(); nall=nabs=0; tag_run_ok=None
    scratch=Path(args.scratch).resolve() if args.scratch else out
    scratch.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=sample+'_',dir=scratch) as temp:
        work=Path(temp); pending=[]; jobs=[]
        for i,path in enumerate(paths):
            try: n,data=one_file(path,args.step,args.event_id_branch)
            except ana.InputFileError as exc:
                records.append(dict(ginuke=path,ghep='',status='ginuke_error',generated=0,absorption=0,QD=0,MN=0,Unknown=0,error=str(exc)))
                print(f'SKIP {path}: {exc}',flush=True); continue
            na=len(data['entry']); nall+=n; nabs+=na
            fill(groups['All'],data,np.ones(na,dtype=bool))
            row=dict(ginuke=path,ghep='',status='ok',generated=n,absorption=na,QD=0,MN=0,Unknown=0,error=''); records.append(row)
            if model in HA and na:
                stem=f'{i:06d}'; cache=work/f'{stem}.npz'; np.savez(cache,**data)
                req=work/f'{stem}.req'; tagout=work/f'{stem}.tsv'; reused=None
                matches=gp.get(canonical(path,'ginuke'),[])
                failure=None
                if not do_tags: failure=10
                elif len(matches)!=1: failure=6; row['error']=f'GHEP matches: {matches}'
                elif np.any(data['iev']<0) or len(np.unique(data['iev']))!=na: failure=7; row['error']='Absorption event IDs absent, negative, or nonunique'
                else:
                    row['ghep']=matches[0]
                    old=old_tags.get(str(Path(path).resolve()))
                    reused=verified_old_tags(old,data,matches[0])
                    if reused is not None:
                        tags,status,actual,np_,nn=reused
                        # Store in the same verified TSV format used by the ROOT macro.
                        np.savetxt(tagout,np.column_stack((data['entry'],data['iev'],actual,tags,status,np_,nn)),fmt='%d',delimiter='\t')
                        reused_files+=1
                    else:
                        np.savetxt(req,np.stack((data['entry'],data['iev']),axis=1),fmt='%d',delimiter='\t')
                        jobs.append((matches[0],str(req),str(tagout),str(n)))
                pending.append((row,cache,tagout,failure))
            if (i+1)%10==0 or i+1==len(paths): print(f'{sample} ginuke {i+1}/{len(paths)}; {nall:,} generated; {nabs:,} abs',flush=True)
        if old_tags: print(f'{sample}: reused fully verified GHEP tags for {reused_files} files; {len(jobs)} files to tag',flush=True)
        if jobs:
            manifest=work/'jobs.tsv'; manifest.write_text(''.join('\t'.join(j)+'\n' for j in jobs))
            macro=Path(__file__).with_name('TagGHEPAbs.C').resolve()
            expression=f'{macro}({json.dumps(str(manifest))})'
            log=out/f'{sample}_ghep.log'
            try:
                with log.open('w') as f: result=subprocess.run([args.root,'-l','-b','-q',expression],stdout=f,stderr=subprocess.STDOUT)
                tag_run_ok=(result.returncode==0)
            except OSError as exc:
                log.write_text(str(exc)); tag_run_ok=False
            if not tag_run_ok: print(f'WARNING: ROOT tagging failed; see {log}',flush=True)
        for row,cache,tagout,failure in pending:
            with np.load(cache,allow_pickle=False) as a: data={k:a[k] for k in a.files}
            na=len(data['entry'])
            if failure is None: tags,status,actual,np_,nn=load_tags(tagout,data)
            else:
                tags=np.zeros(na,dtype=np.int8); status=np.full(na,failure,dtype=np.int8)
                actual=np.full(na,-1,dtype=np.int64); np_=actual.copy(); nn=actual.copy()
            for tag,name in TAG_NAMES.items():
                mask=tags==tag; row[name]=int(mask.sum()); branch_counts[name]+=row[name]; fill(groups[name],data,mask)
            status_counts.update(map(int,status))
            if row['Unknown']:
                row['status']='tag_incomplete'; row['error']=(row['error']+'; ' if row['error'] else '')+str({STATUS[k]:v for k,v in Counter(map(int,status)).items() if k})
            atomic_npz(tagdir/f'{cache.stem}.npz',entry=data['entry'],iev=data['iev'],ghep_iev=actual,tag=tags,status=status,ginuke_np=data['np'],ginuke_nn=data['nn'],ghep_np=np_,ghep_nn=nn,ginuke=np.array(row['ginuke']),ghep=np.array(row['ghep']))
            cache.unlink()
        # Exact closure: absence of a verified tag never removes inclusive events.
        if model in HA:
            assert sum(branch_counts.values())==nabs
            for k,h in groups['All'][0].items():
                assert np.array_equal(h,sum(groups[g][0][k] for g in TAG_NAMES.values())),k
                for fld in groups['All'][1][k]: assert groups['All'][1][k][fld]==sum(groups[g][1][k][fld] for g in TAG_NAMES.values()),(k,fld)
        for name,(hist,flow) in groups.items():
            for k,h in hist.items():
                fl=flow[k]; assert h.sum()+fl['missing']+fl['nonfinite']+fl['out_of_range']==fl['entries'],(name,k)
        with (out/f'{sample}_manifest.csv').open('w',newline='') as f:
            fields=['ginuke','ghep','status','generated','absorption','QD','MN','Unknown','error']; writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(records)
        if not nall: print(f'WARNING: no readable ginuke events for {sample}'); return
        meta=dict(model=model,energy=energy,extension_version=2,reused_tag_files=reused_files,reuse_tags=args.reuse_tags,n_generated=nall,n_abs=nabs,n_files_available=n_available,n_files_attempted=len(paths),n_files_skipped=sum(r['status']=='ginuke_error' for r in records),branch_counts=dict(branch_counts),status_counts={STATUS[k]:v for k,v in status_counts.items()},tag_run_ok=tag_run_ok,source=args.source,seed=args.seed,flow={name:g[1] for name,g in groups.items()},pairs=PAIRS,files=[r['ginuke'] for r in records if r['status']!='ginuke_error'])
        hist={f'{name}__{k}':h for name,(hh,_) in groups.items() for k,h in hh.items()}
        pair_axes={f'edges_{axis}__{pair}':ed for pair in PAIRS for axis,ed in zip(('x','y'),pair_edges(pair))}
        atomic_npz(target,metadata=np.array(json.dumps(meta)),edges=ana.EDGES,edges2=EDGES2,**pair_axes,**hist)
    print(f'{sample}: {nall:,} generated; {nabs:,} abs; {dict(branch_counts)}; {dict(meta["status_counts"])}; {target}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',nargs='+',choices=ana.MODELS,default=ana.MODELS)
    ap.add_argument('--energy',nargs='+',type=int,choices=ana.ENERGIES,default=ana.ENERGIES)
    ap.add_argument('--base',default=str(ana.BASE)); ap.add_argument('--out',required=True); ap.add_argument('--source',help='Use files listed in existing Version 2 NPZ metadata')
    ap.add_argument('--scratch',help='Temporary per-absorption kinematics and tag requests (default: output directory)'); ap.add_argument('--max-files',type=int); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--step',default='64 MB')
    ap.add_argument('--reuse-tags',help='Previous supplemental directory; reuse only fully verified tags for exact matching files')
    ap.add_argument('--skip-existing',action='store_true',help='Skip samples with an existing final supplemental NPZ; use only with unchanged processing settings')
    ap.add_argument('--event-id-branch',default='iev'); ap.add_argument('--root',default='root'); ap.add_argument('--no-ghep',action='store_true',help='Inclusive-only diagnostic, hA tags all Unknown')
    args=ap.parse_args()
    if args.max_files is not None and args.max_files<1: ap.error('--max-files must be positive')
    if args.reuse_tags and not Path(args.reuse_tags).is_dir(): ap.error(f'Tag reuse directory does not exist: {args.reuse_tags}')
    if args.reuse_tags and args.no_ghep: ap.error('--reuse-tags cannot be combined with --no-ghep')
    if args.source and not Path(args.source).is_dir(): ap.error(f'Source directory does not exist: {args.source}')
    missing=[]
    for model in dict.fromkeys(args.model):
        for energy in dict.fromkeys(args.energy):
            try:
                process(model,energy,args)
            except MissingSourceSample as exc:
                missing.append((model,energy))
                print(f'SKIP {model} {energy}: {exc}',flush=True)
    if missing:
        print(f'Missing source samples ({len(missing)}): '+', '.join(f'{m} {e}' for m,e in missing),flush=True)
if __name__=='__main__': main()
