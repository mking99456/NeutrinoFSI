#!/usr/bin/env python3
"""Independent GST CCNp0pi selection histograms, resumable per-file caches."""
import argparse, json, hashlib, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
import numpy as np
from cc1p0pi_common import *

BRANCHES=['neu','tgt','cc','nc','wght','pxv','pyv','pzv','El','pxl','pyl','pzl','pxn','pyn','pzn','En',*FLAGS]+[x+s for s in ('i','f') for x in ('pdg','E','px','py','pz')]

def add(d,k,v):
 if k in d: d[k]+=v
 else: d[k]=np.array(v,copy=True)
def savejson(p,d):
 tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2)); tmp.replace(p)
def savenpz(p,d):
 tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**d); tmp.replace(p)
def load(p):
 with np.load(p,allow_pickle=False) as f: return {k:f[k] for k in f.files}
@lru_cache(None)
def classify(pdg):
 """(heavier meson veto, visible species). Exclude ions and nonhadrons."""
 n=abs(int(pdg))
 if 1000000000<=n<1100000000: return False,False
 if n in (2212,211,111): return False,True
 if n==2112: return False,False
 if n in (11,12,13,14,15,16,17,18,22): return False,False
 from particle import PDGID
 pid=PDGID(int(pdg))
 if not pid.is_valid: raise ValueError(f'Unrecognized GST PDG {pdg}; inspect particle inventory before changing veto')
 if pid.is_hadron and pid.three_charge is None: raise ValueError(f'Undefined charge for hadron {pdg}')
 return bool(pid.is_meson),bool(pid.is_hadron and pid.three_charge!=0)

def flat(a,s):
 import awkward as ak
 col=lambda x: np.asarray(ak.to_numpy(x))
 codes=col(ak.flatten(a['pdg'+s],axis=1)).astype(np.int64)
 counts=col(ak.num(a['pdg'+s],axis=1)).astype(np.int64); n=len(counts)
 for k in ('E','px','py','pz'):
  if not np.array_equal(col(ak.num(a[k+s],axis=1)),counts): raise ValueError('jagged length mismatch '+k+s)
 event=np.repeat(np.arange(n),counts)
 e=col(ak.flatten(a['E'+s],axis=1)).astype(float)
 p=np.column_stack([col(ak.flatten(a[k+s],axis=1)) for k in ('px','py','pz')]).astype(float)
 if not np.isfinite(p).all() or not np.isfinite(e).all(): raise ValueError('nonfinite hadron four-vector')
 unique,inv=np.unique(codes,return_inverse=True)
 heavy,vis=np.asarray([classify(c) for c in unique],dtype=bool).reshape(-1,2)[inv].T
 return codes,event,e,p,heavy,vis,n

def vector_sum(event,p,mask,n):
 count=np.bincount(event[mask],minlength=n)
 vec=np.column_stack([np.bincount(event[mask],weights=p[mask,k],minlength=n) for k in range(3)])
 vec=vec.astype(float); vec[count==0]=np.nan
 return vec

def ranked_protons(event,p,proton,n):
 """Sort by momentum, descending, stable ties in GST record order."""
 idx=np.flatnonzero(proton)
 idx=idx[np.lexsort((idx,-norm(p[idx]),event[idx]))]
 events=event[idx]
 # rank within each sorted event, including empty-chunk case
 i=np.arange(len(idx)); first=np.r_[True,events[1:]!=events[:-1]][:len(idx)]
 rank=i-np.maximum.accumulate(np.where(first,i,0)) if len(i) else i
 out=[]
 for k in range(4):
  v=np.full((n,3),np.nan); sel=rank==k; v[events[sel]]=p[idx[sel]]; out.append(v)
 return out

def stage_kinematics(f,selection,mu,el,z):
 codes,event,e,p,heavy,vis,n=f; kind,plo,phi,pilo,mlo,mhi=selection
 momentum=norm(p)
 pval=e-MP if kind=='ke' else momentum
 pival=e-MPI if kind=='ke' else momentum
 muval=el-MMU if kind=='ke' else norm(mu)
 proton=(codes==2212)&(pval>=plo)
 pip=(codes==211)&((pival>=pilo) if pilo else True)
 pim=(codes==-211)&((pival>=pilo) if pilo else True)
 pi0=codes==111
 veto=heavy | (codes==-2212) | (np.abs(codes)==13)
 count=lambda mask: np.bincount(event[mask],minlength=n)
 np_,npp,npm,np0,other=map(count,(proton,pip,pim,pi0,veto))
 npi=npp+npm+np0
 topology=np.where(npi==0,np.minimum(np_,4),np.where(npi>=2,8,np.where(npp==1,5,np.where(npm==1,6,7))))
 topology[other>0]=9
 eligible=(npi==0)&(other==0)&(muval>=mlo)
 if phi is not None: eligible &= count(proton & (pval>phi))==0
 if mhi is not None: eligible &= muval<=mhi
 ranks=ranked_protons(event,p,proton,n)
 # Same p/pi cuts as topology, other charged hadrons and pi0 without cuts.
 visible=vis & ((np.abs(codes)!=2212)|(pval>=plo)) & ((np.abs(codes)!=211)|((pival>=pilo) if pilo else True))
 total=vector_sum(event,p,proton,n)
 values=observables(mu,ranks[0],z)
 for prefix,v in (('total_',total),('visible_',vector_sum(event,p,visible,n)),('visible_all_',vector_sum(event,p,vis,n))):
  obs=observables(mu,v,z)
  values.update({prefix+k:obs[k] for k in TKI_SUFFIXES})
 for rank,v in enumerate(ranks[1:],2):
  values[f'p{rank}_p']=norm(v); values[f'p{rank}_costh']=np.clip(dot(unit(v),z),-1,1)
 values['total_p']=norm(total); values['total_costh']=np.clip(dot(unit(total),z),-1,1)
 values['sum_p_ke']=np.bincount(event[proton],weights=e[proton]-MP,minlength=n)
 return eligible,np_,topology,values

def multiplicity_mask(eligible,count,bounds):
 lo,hi=bounds
 return eligible & (count>=lo) & ((count<=hi) if hi is not None else True)

def stage(f,selection,mu,el,z):
 # String selection names allow all multiplicities; legacy tuple means exactly 1p.
 bounds=SELECTION_BOUNDS[selection] if isinstance(selection,str) else (1,1)
 profile=SELECTIONS[selection] if isinstance(selection,str) else selection
 eligible,count,topology,values=stage_kinematics(f,profile,mu,el,z)
 return multiplicity_mask(eligible,count,bounds),topology,values

def accumulate(out,a,selections,allow_nonunit):
 import awkward as ak
 col=lambda x: np.asarray(ak.to_numpy(x))
 neu=col(a['neu']); cc=col(a['cc']).astype(bool); nc=col(a['nc']).astype(bool); w=col(a['wght'])
 if np.any(neu!=14) or np.any(cc&nc) or not np.isfinite(w).all(): raise ValueError('invalid flavour/current/weight')
 keep=cc&(col(a['tgt'])==1000180400)
 add(out,'audit',[len(a),keep.sum(),(w[keep]!=1).sum()])
 if not allow_nonunit and np.any(w[keep]!=1): raise ValueError('nonunit CC weights; use --allow-nonunit only for explicitly unweighted comparison')
 a=a[keep]
 vec=lambda keys: np.column_stack([col(a[k]) for k in keys]).astype(float)
 nu=vec(('pxv','pyv','pzv')); mu=vec(('pxl','pyl','pzl')); el=col(a['El']); z=unit(nu)
 if not np.isfinite(z).all() or not np.isfinite(mu).all() or not np.isfinite(el).all(): raise ValueError('bad lepton four-vector')
 flags=np.column_stack([col(a[k]).astype(bool) for k in FLAGS]); nf=flags.sum(axis=1)
 mode=np.where(nf==0,6,np.where(nf>1,7,np.argmax(flags,axis=1))).astype(np.int64)
 add(out,'mode_cc',np.bincount(mode,minlength=len(MODES)))
 fi,ff=flat(a,'i'),flat(a,'f')
 # QE validation, independent of the selection thresholds.
 codes,event,e,p,heavy,vis,n=fi
 num=np.bincount(event,minlength=n); pp=codes==2212
 pn=np.bincount(event[pp],minlength=n)
 clean=(mode==0)&(num==1)&(pn==1)
 pv=np.column_stack([np.bincount(event[pp],weights=p[pp,k],minlength=n) for k in range(3)])
 hit=vec(('pxn','pyn','pzn')); en=col(a['En']); hp=norm(hit)
 qv=observables(mu,pv,z)
 qc=dict(hit_p=hp,hit_deficit=np.sqrt(.939565421**2+hp**2)-en,hit_pl=dot(hit,z),**{k:qv[k] for k in ('dptx','dpty','dalpha')})
 add(out,'qc_n',[clean.sum()]); residual=norm(mu+pv-nu-hit)
 add(out,'qc_closure',[residual[clean].sum(),(residual[clean]**2).sum()])
 for k,(_,edges) in QC.items(): add(out,'qc/'+k,np.bincount(bins(qc[k][clean],edges),minlength=len(edges)+2))
 accumulate_selections(out,fi,ff,mu,el,z,mode,selections)

def accumulate_selections(out,fi,ff,mu,el,z,mode,selections):
 # Evaluate a threshold profile once, then reuse it for all its multiplicity cuts.
 for profile in dict.fromkeys(SELECTION_PROFILE[name] for name in selections):
  ei,ni,it,x=stage_kinematics(fi,PROFILES[profile],mu,el,z)
  ef,nf,jt,y=stage_kinematics(ff,PROFILES[profile],mu,el,z)
  for name in (s for s in selections if SELECTION_PROFILE[s]==profile):
   pre=multiplicity_mask(ei,ni,SELECTION_BOUNDS[name]); post=multiplicity_mask(ef,nf,SELECTION_BOUNDS[name])
   masks=(pre&~post,pre&post,pre&post,~pre&post)
   add(out,name+'/membership',np.stack([np.bincount(mode[m],minlength=len(MODES)) for m in masks]))
   # Both topology and selection membership retained; topology is not equivalent to selection (upper/muon cuts).
   add(out,name+'/transition',np.bincount((mode*2+pre.astype(int))*2+post.astype(int),minlength=len(MODES)*4).reshape(len(MODES),2,2))
   # For gained events record primary topology; for lost events record final topology.
   add(out,name+'/feed',np.stack([np.bincount((mode*len(TOPO)+t)[m],minlength=len(MODES)*len(TOPO)).reshape(len(MODES),len(TOPO)) for m,t in ((masks[3],it),(masks[0],jt))]))
   for k,(_,edges) in VARIABLES.items():
    add(out,name+'/'+k,np.stack([hist_modes(v[k],mode,m,edges) for v,m in zip((x,x,y,y),masks)]))

def validate(d,selections):
 assert d['mode_cc'].sum()==d['audit'][1]
 for k in QC: assert d['qc/'+k].sum()==d['qc_n'][0]
 for s in selections:
  mem=d[s+'/membership']; tr=d[s+'/transition']; assert np.array_equal(mem,np.stack([tr[:,1,0],tr[:,1,1],tr[:,1,1],tr[:,0,1]]))
  assert np.array_equal(tr.sum(axis=(1,2)),d['mode_cc'])
  assert np.array_equal(d[s+'/feed'].sum(axis=2),mem[[3,0]])
  for k in VARIABLES: assert np.array_equal(d[s+'/'+k].sum(axis=2),mem)

 # Exclusive-to-inclusive closure is checked on stage marginals (NOT membership states).
 for profile in PROFILES:
  for inc,suffixes in (('_Np',('', '_2p','_3p','_4plusp')),('_Mp',('_2p','_3p','_4plusp'))):
   names=[profile+k for k in suffixes]; target=profile+inc
   if target not in selections or not set(names)<=set(selections): continue
   for k in ('membership',*VARIABLES):
    for sl in (slice(0,2),slice(2,4)):
     assert np.array_equal(d[target+'/'+k][sl].sum(axis=0),sum(d[t+'/'+k][sl].sum(axis=0) for t in names)), (target,k,sl)
 for name in selections:
  if SELECTION_BOUNDS[name]==(1,1):
   for k in TKI_SUFFIXES: assert np.array_equal(d[name+'/'+k],d[name+'/total_'+k]),(name,k)
  for k in ('mu_p','mu_costh'): assert np.array_equal(d[name+'/'+k][1],d[name+'/'+k][2]),(name,k)

def process(task):
 path,out,selections,step,allow,signature,expected=task
 import uproot
 path=Path(path); cache=Path(out)/'file_cache'/(hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]+'.npz')
 try:
  if cache.exists(): d=load(cache); validate(d,selections); return str(cache),True
  d={}
  with uproot.open(path) as f:
   t=f['gst']; missing=set(BRANCHES)-set(t.keys()); n=t.num_entries
   if missing or n<=0 or (expected and n!=expected): raise ValueError(f'missing={missing}; entries={n}; expected={expected}')
   for a in t.iterate(BRANCHES,step_size=step,library='ak'): accumulate(d,a,selections,allow)
  if d['audit'][0]!=n: raise ValueError('entry count mismatch')
  st=path.stat()
  if [st.st_size,st.st_mtime_ns]!=signature[2:4]: raise ValueError('input changed during production')
  validate(d,selections); savenpz(cache,d); return str(cache),False
 except Exception as e: raise RuntimeError(f'{path}: {e}') from e

def discover(base,models,jobs,max_files,allow_missing):
 maps={}
 for m in models:
  folder=Path(base)/MODELS[m]/'numu'; mp={}
  for p in sorted(folder.glob('*/gntp.*.gst.root')):
   if not p.parent.name.isdigit(): continue
   j=int(p.parent.name)
   if j in mp: raise ValueError(f'duplicate files in {m} job {j}')
   mp[j]=p.resolve()
  maps[m]=mp
 common=set.intersection(*(set(x) for x in maps.values()))
 if jobs is None:
  ids=sorted(common)
  if max_files is None and not allow_missing and set(ids)!=set(range(100)): raise ValueError(f'expected jobs 0..99; found {ids}; use --allow-missing-jobs only after audit')
 else:
  ids=sorted(set(jobs)); missing=set(ids)-common
  if missing: raise ValueError(f'jobs missing from one or more models: {missing}')
 if max_files is not None: ids=ids[:max_files]
 if not ids: raise ValueError('no common GST jobs')
 print('Common selected jobs:',ids,flush=True)
 return [(m,j,maps[m][j]) for m in models for j in ids]

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base',default=BASE); p.add_argument('--out',required=True); p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS)); sg=p.add_mutually_exclusive_group(); sg.add_argument('--selections',nargs='+',choices=SELECTIONS,default=list(DEFAULT_SELECTIONS)); sg.add_argument('--all-selections',action='store_true'); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--max-files',type=int); g.add_argument('--all-files',action='store_true'); g.add_argument('--jobs',nargs='+',type=int); p.add_argument('--allow-missing-jobs',action='store_true'); p.add_argument('--expected-entries',type=int,default=200000,help='0 disables fixed entry-count check'); p.add_argument('--allow-nonunit',action='store_true'); p.add_argument('--workers',type=int,default=1); p.add_argument('--step-size',default='25 MB'); a=p.parse_args()
 if a.all_selections: a.selections=list(SELECTIONS)
 if a.workers<1 or a.expected_entries<0 or (a.max_files is not None and a.max_files<1): p.error('invalid workers/file/entry limit')
 if len(set(a.models))!=len(a.models) or len(set(a.selections))!=len(a.selections): p.error('duplicate models or selections')
 chosen=discover(a.base,a.models,a.jobs,a.max_files,a.allow_missing_jobs); out=Path(a.out).resolve(); (out/'file_cache').mkdir(parents=True,exist_ok=True)
 # Fingerprint source/schema + input stat + dependency versions. Fresh directory when replacement files arrive.
 codehash=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('cc1p0pi_common.py').read_bytes()).hexdigest()
 deps={k:version(k) for k in ('numpy','awkward','uproot','particle')}
 rows=[]; tasks=[]
 for m,j,path in chosen:
  st=path.stat(); sig=[VERSION,str(path),st.st_size,st.st_mtime_ns,a.selections,a.allow_nonunit,a.expected_entries,codehash,deps]
  rows.append(dict(model=m,job=j,path=str(path),signature=sig)); tasks.append((str(path),str(out),a.selections,a.step_size,a.allow_nonunit,sig,a.expected_entries))
 cfg=dict(version=VERSION,models=a.models,selections=a.selections,inputs=rows,dependencies=deps,codehash=codehash,profiles={s:list(SELECTIONS[s]) for s in a.selections},multiplicity={s:list(SELECTION_BOUNDS[s]) for s in a.selections},variables={k:[label,edges.tolist()] for k,(label,edges) in VARIABLES.items()})
 conf=out/'selection.json'
 if conf.exists() and json.loads(conf.read_text())!=cfg: raise ValueError('configuration or input fingerprints changed; choose a fresh --out')
 savejson(conf,cfg); manifest=out/'manifest.json'; savejson(manifest,dict(status='running',files=[]))
 done=[]; aggregates={}; ex=ProcessPoolExecutor(max_workers=a.workers) if a.workers>1 else None
 try:
  it=ex.map(process,tasks) if ex else map(process,tasks)
  for r,(cache,cached) in zip(rows,it):
   d=load(cache); m=r['model']; agg=aggregates.setdefault(m,{})
   for k,v in d.items(): add(agg,k,v)
   done.append(dict(model=m,job=r['job'],path=r['path'],cache=cache,entries=int(d['audit'][0])))
   print(f'{len(done)}/{len(rows)} {m} job {r["job"]}: {d["audit"][0]:,}'+(' cached' if cached else ''),flush=True)
   savejson(manifest,dict(status='running',files=done))
  for m,d in aggregates.items(): validate(d,a.selections); savenpz(out/f'{m}.npz',d)
  savejson(manifest,dict(status='complete',files=done))
 except BaseException:
  savejson(manifest,dict(status='incomplete',files=done)); raise
 finally:
  if ex: ex.shutdown()
if __name__=='__main__': main()
