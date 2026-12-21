#!/usr/bin/env python3
"""Plot compact selected-topology spectra, mechanism stacks, and FSI feed-in/out."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cc1p0pi_common import *

def load(p):
 with np.load(p,allow_pickle=False) as f: return {k:f[k] for k in f.files}
def sty(m): return dict(color=COLORS[m],linestyle='--' if m.endswith('2025') else '-')
def selected(d,s,v,stage): return d[s+'/'+v][slice(0,2) if stage==0 else slice(2,4)].sum(axis=0)
def normalized(h,norm,cc):
 den=cc if norm=='rate' else h.sum()
 return 100*h[:,2:-1]/den if den>0 else np.full(h[:,2:-1].shape,np.nan)
def output(fig,path,formats):
 for ext in formats: fig.savefig(path.with_suffix('.'+ext),dpi=150,bbox_inches='tight')
 plt.close(fig)
def ratio(a,b): return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
def overlay(data,s,v,norm,folder,formats):
 label,e=VARIABLES[v]; fig,axes=plt.subplots(2,2,figsize=(12,7),sharex='col',gridspec_kw={'height_ratios':[3,1]},layout='constrained')
 for st in (0,1):
  ax,rax=axes[:,st]; ref=normalized(selected(data['hA2018'],s,v,st),norm,data['hA2018']['audit'][1]).sum(axis=0)
  for m,d in data.items():
   h=normalized(selected(d,s,v,st),norm,d['audit'][1]).sum(axis=0)
   ax.stairs(h,e,label=m,**sty(m)); rax.stairs(ratio(h,ref),e,**sty(m))
  ax.set_title(['Pre-FSI: pre-selected','Post-FSI: post-selected'][st]); ax.set_ylabel('% of inclusive CC / bin' if norm=='rate' else '% of selected / bin'); ax.legend(fontsize=8); rax.axhline(1,color='gray',lw=1); rax.set(xlabel=label,ylabel='/ hA2018'); rax.grid(alpha=.2)
 fig.suptitle(f'{s} | {norm} normalization'); output(fig,folder/f'{s}__{v}__{norm}__overlay',formats)
def stacks(data,s,v,norm,folder,formats):
 label,e=VARIABLES[v]; fig,axes=plt.subplots(2,len(data),figsize=(3.15*len(data),7),sharex=True,sharey=True,squeeze=False,layout='constrained')
 for st in (0,1):
  for j,(m,d) in enumerate(data.items()):
   ax=axes[st,j]; h=normalized(selected(d,s,v,st),norm,d['audit'][1]); bottom=np.zeros(len(e)-1)
   for k,mode in enumerate(MODES):
    ax.bar(e[:-1],h[k],width=np.diff(e),bottom=bottom,align='edge',color=MODE_COLORS[k],label=mode,linewidth=0); bottom+=h[k]
   ax.stairs(bottom,e,color='black',lw=.8); ax.set_title(m+' | '+('pre' if st==0 else 'post'),fontsize=10)
   if j==0: ax.set_ylabel('% CC / bin' if norm=='rate' else '% selected / bin')
   if st==1: ax.set_xlabel(label)
 handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.045),ncol=len(MODES),fontsize=9); fig.suptitle(f'{s} | true primary interaction composition | {norm}'); output(fig,folder/f'{s}__{v}__{norm}__stacks',formats)
def gain_loss(data,s,v,folder,formats):
 label,e=VARIABLES[v]; fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True,sharey=True,layout='constrained');
 for ax,(m,d) in zip(axes.flat,data.items()):
  h=100*d[s+'/'+v].sum(axis=1)[:,2:-1]/d['audit'][1]
  for k,c,ls in [(0,'tab:red','-'),(1,'0.4','--'),(2,'0.15','-'),(3,'tab:blue','-')]: ax.stairs(h[k],e,label=STATES[k],color=c,linestyle=ls)
  ax.set(title=m,xlabel=label,ylabel='% inclusive CC / bin'); ax.legend(fontsize=7)
 for ax in list(axes.flat)[len(data):]: ax.set_visible(False)
 fig.suptitle(s+' | selection membership and kinematic changes'); output(fig,folder/f'{s}__{v}__gain_loss',formats)
def selection_summary(data,s,folder,formats,writer,feedwriter):
 fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained'); pos=np.arange(len(data));
 for st in (0,1):
  ax=axes[st]; bottom=np.zeros(len(data)); vals=np.array([100*d[s+'/membership'][slice(0,2) if st==0 else slice(2,4)].sum(axis=0)/d['audit'][1] for d in data.values()])
  for k,mode in enumerate(MODES): ax.bar(pos,vals[:,k],bottom=bottom,color=MODE_COLORS[k],label=mode); bottom+=vals[:,k]
  ax.set_title(['Pre-selected','Post-selected'][st]); ax.set_ylabel('% inclusive CC'); ax.set_xticks(pos,list(data),rotation=45,ha='right')
 axes[1].legend(fontsize=8)
 ax=axes[2]; states=np.array([100*d[s+'/membership'].sum(axis=1)/d['audit'][1] for d in data.values()]);
 for j,k in enumerate((0,1,3)): ax.bar(pos+(j-1)*.25,states[:,k],.25,label=STATES[k])
 ax.set_xticks(pos,list(data),rotation=45,ha='right'); ax.set_ylabel('% inclusive CC'); ax.set_title('Lost / retained / gained'); ax.legend(fontsize=8); fig.suptitle(s); output(fig,folder/f'{s}__summary',formats)
 for m,d in data.items():
  tr=d[s+'/transition']; mem=d[s+'/membership']; cc=int(d['audit'][1])
  for k,mode in enumerate(MODES):
   npre=int(mem[:2,k].sum()); npost=int(mem[2:,k].sum()); writer.writerow([s,m,mode,cc,int(d['mode_cc'][k]),npre,npost,int(mem[0,k]),int(mem[1,k]),int(mem[3,k]),100*npre/cc,100*npost/cc])
   for f,kind in enumerate(('gained_origin','lost_destination')):
    for t,top in enumerate(TOPO): feedwriter.writerow([s,m,mode,kind,top,int(d[s+'/feed'][f,k,t])])
 # Mode-summed feed-in/out: normalized to inclusive CC (not to gained/lost only).
 fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained'); width=.8/len(data); x=np.arange(len(TOPO))
 for f,ax in enumerate(axes):
  for j,(m,d) in enumerate(data.items()): ax.bar(x+(j-(len(data)-1)/2)*width,100*d[s+'/feed'][f].sum(axis=0)/d['audit'][1],width,label=m,color=COLORS[m],alpha=.65 if m.endswith('2025') else 1,hatch='//' if m.endswith('2025') else None)
  ax.set_xticks(x,TOPO,rotation=30,ha='right'); ax.set_ylabel('% inclusive CC'); ax.set_title(['Primary topology of gained events','Final topology of lost events'][f]); ax.legend(ncol=3,fontsize=8)
 fig.suptitle(s+' | topology feed-in / feed-out'); output(fig,folder/f'{s}__feed',formats)
def qc(data,manifest,folder,formats):
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained');
 for ax,(k,(label,e)) in zip(axes.flat,QC.items()):
  for m,d in data.items():
   h=d['qc/'+k]; n=h.sum(); ax.stairs(100*h[2:-1]/n if n else np.zeros(len(e)-1),e,label=m,**sty(m))
  ax.set(xlabel=label,ylabel='% clean pre-QE / bin'); ax.legend(fontsize=7)
 fig.suptitle('Primary-vertex validation: CCQE exactly one proton and no other primary hadrons'); output(fig,folder/'primary_qe_validation',formats)
 # Job-level histogram midpoint means; record tails and denominators.
 rows=[]
 for r in manifest['files']:
  d=load(r['cache']); row={'model':r['model'],'job':r['job'],'n_qe':int(d['qc_n'][0]),'closure_rms_GeV':np.sqrt(d['qc_closure'][1]/d['qc_n'][0]) if d['qc_n'][0] else np.nan}
  for k,(_,e) in QC.items():
   h=d['qc/'+k]; n=h[2:-1].sum(); row[k]=np.dot(h[2:-1],(e[:-1]+e[1:])/2)/n if n else np.nan; row[k+'_outside']=int(h[0]+h[1]+h[-1])
  rows.append(row)
 with (folder/'primary_qe_by_job.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for ax,(k,(label,e)) in zip(axes.flat,QC.items()):
  for m in data:
   rr=sorted((r for r in rows if r['model']==m),key=lambda r:r['job']); ax.plot([r['job'] for r in rr],[r[k] for r in rr],marker='.',label=m,**sty(m))
  ax.set(xlabel='Job',ylabel='Binned mean '+label); ax.legend(fontsize=7)
 fig.suptitle('Primary QE validation by production job (physical bins only)'); output(fig,folder/'primary_qe_by_job',formats)
def threshold_scan(data,selections,folder,formats,suffix=''):
 names=[s+suffix for s in ('p30_pi50','p50_pi50','p70_pi50') if s+suffix in selections]
 if len(names)<2: return
 xs=[1000*SELECTIONS[s][1] for s in names]
 fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
 for m,d in data.items():
  for st in (0,1):
   y=[]; qe=[]
   for s in names:
    h=d[s+'/membership'][slice(0,2) if st==0 else slice(2,4)].sum(axis=0)
    y.append(100*h.sum()/d['audit'][1]); qe.append(100*h[0]/h.sum() if h.sum() else np.nan)
   axes[0,st].plot(xs,y,marker='o',label=m,**sty(m)); axes[1,st].plot(xs,qe,marker='o',**sty(m))
 for st in (0,1):
  axes[0,st].set(title=['Pre-selected','Post-selected'][st],ylabel='Selected / inclusive CC [%]'); axes[0,st].legend(fontsize=8); axes[1,st].set(xlabel='Proton KE threshold [MeV]',ylabel='QE fraction of selection [%]')
 fig.suptitle('Proton threshold scan '+(suffix or '1p')+' (fixed 50 MeV muon and charged-pion KE cuts)'); output(fig,folder/('proton_threshold_scan'+suffix),formats)

def multiplicity_summary(data,selections,folder,formats):
 """One compact pre/post plot per threshold profile with all exclusive bins."""
 for profile in PROFILES:
  names=[profile+k for k in ('','_2p','_3p','_4plusp')]
  if not set(names)<=set(selections): continue
  fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,layout='constrained')
  xx=np.arange(4); width=.8/len(data)
  for st in (0,1):
   sl=slice(0,2) if st==0 else slice(2,4)
   for j,(m,d) in enumerate(data.items()):
    hist=np.stack([d[t+'/membership'][sl].sum(axis=0) for t in names]); n=hist.sum(axis=1)
    axes[0,st].bar(xx+(j-(len(data)-1)/2)*width,100*n/d['audit'][1],width,color=COLORS[m],hatch='//' if m.endswith('2025') else None,alpha=.7 if m.endswith('2025') else 1,label=m)
    purity=np.divide(100*hist[:,0],n,out=np.full(4,np.nan),where=n>0)
    axes[1,st].plot(xx,purity,marker='o',**sty(m))
   axes[0,st].set_title(('Pre' if st==0 else 'Post')+'-FSI'); axes[0,st].set_ylabel('% inclusive CC'); axes[0,st].legend(fontsize=8)
   axes[1,st].set_ylabel('QE fraction [%]'); axes[1,st].set_xticks(xx,['1p','2p','3p','4+p']); axes[1,st].set_xlabel('Selected proton multiplicity')
  fig.suptitle(profile+' | exclusive multiplicity rates and QE purity'); output(fig,folder/(profile+'__multiplicity'),formats)

def compare_tki(data,s,suffix,systems,norm,folder,formats):
 """Same event selections, different momentum sums. Reference ratios stay in overlay()."""
 keys=[SYSTEMS[sys]+suffix for sys in systems]
 label,e=VARIABLES[suffix]; label=label.replace(' (leading p)','')
 fig,axes=plt.subplots(2,len(data),figsize=(max(7,3.15*len(data)),7),sharex=True,sharey=True,squeeze=False,layout='constrained')
 colors={'leading':'black','total':'tab:blue','visible':'tab:green','visible_all':'tab:orange'}
 styles={'leading':'-','total':'--','visible':':','visible_all':'-.'}
 for st in (0,1):
  for j,(m,d) in enumerate(data.items()):
   ax=axes[st,j]
   for sys,key in zip(systems,keys):
    h=normalized(selected(d,s,key,st),norm,d['audit'][1]).sum(axis=0)
    ax.stairs(h,e,color=colors[sys],linestyle=styles[sys],label=SYSTEM_LABELS[sys])
   ax.set_title(m+' | '+('pre' if st==0 else 'post'),fontsize=10)
   if j==0: ax.set_ylabel('% inclusive CC / bin' if norm=='rate' else '% selected / bin')
   if st==1: ax.set_xlabel(label)
 handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=min(4,len(systems)),fontsize=9)
 fig.suptitle(f'{s} | TKI momentum-system comparison | {norm}'); output(fig,folder/f'{s}__{suffix}__{norm}__systems',formats)

def expand_variables(requested,systems):
 # Base TKI names expand into the requested systems; explicit prefixed keys remain exact.
 return list(dict.fromkeys(k for v in requested for k in ([SYSTEMS[sys]+v for sys in systems] if v in TKI_SUFFIXES else [v])))

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',required=True); p.add_argument('--out'); p.add_argument('--selections',nargs='+',choices=SELECTIONS); p.add_argument('--variables',nargs='+',choices=VARIABLES,default=list(CORE)); p.add_argument('--tki-systems',nargs='+',choices=SYSTEMS,default=['leading','total','visible']); p.add_argument('--compare-tki',action='store_true',help='direct system overlays in addition to model ratios'); p.add_argument('--norms',nargs='+',choices=('rate','shape'),default=['rate']); p.add_argument('--formats',nargs='+',choices=('pdf','png'),default=['pdf']); p.add_argument('--no-stacks',action='store_true'); p.add_argument('--gain-loss',action='store_true'); p.add_argument('--qc-only',action='store_true'); a=p.parse_args(); run=Path(a.run_dir); cfg=json.loads((run/'selection.json').read_text()); manifest=json.loads((run/'manifest.json').read_text());
 if manifest['status']!='complete' or cfg['version']!=VERSION or len(manifest['files'])!=len(cfg['inputs']): raise ValueError('incomplete or incompatible production')
 data={m:load(run/f'{m}.npz') for m in cfg['models']}; folder=Path(a.out) if a.out else run/'plots'; folder.mkdir(parents=True,exist_ok=True)
 if any(d['audit'][1]==0 for d in data.values()): raise ValueError('no CC events in one or more models')
 qc(data,manifest,folder,a.formats)
 if a.qc_only: return
 if 'hA2018' not in data: raise ValueError('hA2018 needed for ratio plots')
 selections=a.selections or cfg['selections'];
 if not set(selections)<=set(cfg['selections']): raise ValueError('selection not produced')
 for suffix in MULTIPLICITIES: threshold_scan(data,selections,folder,a.formats,suffix)
 multiplicity_summary(data,selections,folder,a.formats)
 variables=expand_variables(a.variables,a.tki_systems)
 with (folder/'selection_yields.csv').open('w',newline='') as f,(folder/'feed_topologies.csv').open('w',newline='') as g,(folder/'histogram_flows.csv').open('w',newline='') as h:
  w=csv.writer(f); fw=csv.writer(g); hw=csv.writer(h); w.writerow(['selection','model','mode','inclusive_cc','mode_cc','pre','post','lost','retained','gained','pre_pct_cc','post_pct_cc']); fw.writerow(['selection','model','mode','category','topology','count']); hw.writerow(['selection','model','variable','state','mode','undefined','underflow','in_range','overflow'])
  for s in selections:
   selection_summary(data,s,folder,a.formats,w,fw)
   # Skip rank-specific plots when that rank is impossible in this selection.
   hi=SELECTION_BOUNDS[s][1]
   for v in variables:
    if hi is not None and v[:2] in ('p2','p3','p4') and int(v[1])>hi: continue
    for m,d in data.items():
     for i,state in enumerate(STATES):
      for j,mode in enumerate(MODES):
       b=d[s+'/'+v][i,j]; hw.writerow([s,m,v,state,mode,b[0],b[1],b[2:-1].sum(),b[-1]])
    for norm in a.norms:
     overlay(data,s,v,norm,folder,a.formats)
     if not a.no_stacks: stacks(data,s,v,norm,folder,a.formats)
    if a.gain_loss: gain_loss(data,s,v,folder,a.formats)
    print(s,v,flush=True)
   if a.compare_tki:
    for suffix in TKI_SUFFIXES:
     if any(SYSTEMS[sys]+suffix in variables for sys in a.tki_systems):
      for norm in a.norms: compare_tki(data,s,suffix,a.tki_systems,norm,folder,a.formats)
if __name__=='__main__': main()
