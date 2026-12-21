"""Cache-only plotting. No ROOT imports or event processing."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import fsi_definitions as fd
import fsi_analysis as fa

LABELS={'absorption':'Zero recorded pions (absorption)','cex':'Single pi0 (CEX)',
'dcex':'Single pi- (DCEX)','pion_production':'Multiple recorded pions',
'no_interaction_like':'No-interaction-like','scatter_light':'Single pi+ scattering with light baryons',
'scatter_other':'Single pi+ scattering without light baryons (non-intact)',
'elastic_like':'Intact-Ar elastic-like','single_plus_unresolved':'Unresolved single pi+',
'scattering_combined':'Combined scattering'}

def members(c):return fa.COMBINED if c=='scattering_combined' else (c,)
def channel_n(meta,c):return sum(meta['channels'].get(k,0) for k in members(c))

def load_samples(source='fsi_production_v1',models=fd.ACTIVE_MODELS,energies=fd.ENERGIES,allow_partial=False):
    result={}
    for m in models:
        for e in energies:
            p=Path(source)/f'{m}_{e}.npz'
            if not p.is_file():print('Missing',p);continue
            with np.load(p,allow_pickle=False) as z:
                meta=json.loads(z['metadata'].item())
                if meta['signature']['version']!=fa.VERSION or (meta['model'],meta['energy'])!=(m,e):raise ValueError(f'Incompatible {p}')
                if not meta['full_statistics'] and not allow_partial:raise ValueError(f'Partial sample {p}; use allow_partial=True for smoke plots')
            # Keep paths, not all histograms in memory.
            result[m,e]=(meta,p)
    return result

def hist(sample,c,t,obs):
    meta,path=sample; t=int(t)
    if t and (obs.startswith(('particle_','lead_pi','tot_pi','2d_')) or obs in ('pion_ke_loss','pion_E_excess','lead_pion_delta_ke','sublead_pion_ke') or obs.endswith(('_p','_pt','_costh'))):raise ValueError(f'{obs} stored only at threshold 0')
    if t not in meta['thresholds']:raise ValueError(f'Threshold {t} unavailable in {path}')
    h=None; flow=Counter()
    with np.load(path,allow_pickle=False) as z:
        for sub in members(c):
            key=f'{sub}|{t}|{obs}'
            if key not in z:continue
            v=z[key]; h=v.copy() if h is None else h+v; flow.update(meta['flow'][key])
    return h,flow

def topology(sample,c,t):
    meta,_=sample
    if t not in meta['thresholds']:raise ValueError(f'Missing threshold {t}')
    result=Counter()
    for sub in members(c):
        result.update({tuple(map(int,k.split(','))):v for k,v in meta['topologies'].get(f'{sub}|{t}',{}).items()})
    if sum(result.values())!=channel_n(meta,c):raise ValueError(f'Topology count mismatch {c}')
    return result

def finish(fig,path=None,show=False):
    try:
        if path is not None:
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,bbox_inches='tight')
        if show:plt.show()
    finally:plt.close(fig)

def plot_rates(samples,path=None,show=False,channels=None,mode='fraction'):
    channels=channels or ('no_interaction_like','absorption','cex','dcex','pion_production','scattering_combined','scatter_light','scatter_other','elastic_like','single_plus_unresolved')
    if mode not in ('fraction','mb'):raise ValueError(mode)
    fig,axs=plt.subplots((len(channels)+2)//3,3,figsize=(14,3.6*((len(channels)+2)//3)),squeeze=False)
    for ax,c in zip(axs.flat,channels):
        for m in fd.ACTIVE_MODELS:
            xs=[];ys=[];errs=[]
            for e in fd.ENERGIES:
                if (m,e) not in samples:continue
                meta,_=samples[m,e]; n=meta['n_generated']; f=channel_n(meta,c)/n
                if mode=='mb':
                    from production_plots import scale
                    factor=scale(m,e)
                else:factor=100.
                xs.append(e);ys.append(f*factor);errs.append(np.sqrt(f*(1-f)/n)*factor)
            if xs:
                color,ls=fd.STYLES[m];ax.errorbar(xs,ys,yerr=errs,color=color,ls=ls,marker='o',ms=3,label=m)
        ax.set(title=LABELS[c],xlabel='Incident KE [MeV]',ylabel='Generated events [%]' if mode=='fraction' else 'Provisional cross section [mb]',ylim=(0,None));ax.grid(alpha=.2)
    for ax in list(axs.flat)[len(channels):]:ax.set_visible(False)
    handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=6);fig.tight_layout(rect=(0,0,1,.95));finish(fig,path,show)

def plot_1d(samples,c,e,obs,t=0,mode='per_channel',path=None,show=False):
    edges=fa.OBS[obs]; rows=[];fig,ax=plt.subplots(figsize=(8.5,5)); plotted=False; populated=[]
    for m in fd.ACTIVE_MODELS:
        if (m,e) not in samples:continue
        sample=samples[m,e];meta,_=sample;n=channel_n(meta,c)
        if not n:continue
        h,f=hist(sample,c,t,obs)
        if h is None:continue
        denom={'per_channel':n,'shape':h.sum(),'per_generated':meta['n_generated'],'counts':1}.get(mode)
        if mode=='mb':
            from production_plots import scale
            denom=meta['n_generated']/scale(m,e)
        if denom is None:raise ValueError(mode)
        rows.append({'model':m,'channel_events':n,'in_range':int(h.sum()),**dict(f)})
        # Absent species: leading histograms are all missing; show no zero-shaped curve.
        if not denom or not h.sum():continue
        v=h/denom if mode=='counts' else h/denom/np.diff(edges);color,ls=fd.STYLES[m]
        ax.stairs(v,edges,color=color,ls=ls,label=m);plotted=True
        populated.extend(np.flatnonzero(h).tolist())
    if not plotted:plt.close(fig);return rows
    xlabel=obs.replace('_',' ')+(' [MeV]' if edges is fa.KE or edges is fa.SIGNED else ' [MeV/c]' if edges is fa.P else '')
    ylabel={'shape':'In-range probability density','per_channel':'Entries / channel event / bin width','per_generated':'Entries / generated event / bin width','counts':'Entries / bin','mb':'Provisional differential cross section [mb / unit]'}[mode]
    ax.set(xlabel=xlabel,ylabel=ylabel,title=f'{LABELS[c]} | {e} MeV | baryon KE cut {t} MeV');ax.legend(fontsize=8);ax.grid(alpha=.2)
    # Show full populated extent, including anomalies, not a silent energy truncation.
    if edges is not fa.COS and populated:
        lo=min(0,edges[min(populated)]); hi=max(0,edges[max(populated)+1]); pad=max(10,.04*(hi-lo));ax.set_xlim(lo,min(edges[-1],hi+pad))
    fig.tight_layout();finish(fig,path,show);return rows

def plot_2d(samples,c,e,obs,path=None,show=False):
    _,_,xe,ye=fa.PAIRS[obs];data=[]
    for m in fd.ACTIVE_MODELS:
        if (m,e) not in samples:continue
        sample=samples[m,e];n=channel_n(sample[0],c)
        if not n:continue
        h,f=hist(sample,c,0,'2d_'+obs)
        if h is not None and h.sum():data.append((m,h*100/n))
    if not data:return
    fig,axs=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True,layout='constrained');norm=Normalize(0,max(x.max() for _,x in data))
    for ax,(m,h) in zip(axs.flat,data):
        im=ax.pcolormesh(xe,ye,h.T,norm=norm,cmap='viridis');ax.set(title=m,xlabel=fa.PAIRS[obs][0],ylabel=fa.PAIRS[obs][1])
    for ax in list(axs.flat)[len(data):]:ax.set_visible(False)
    occupied=np.argwhere(np.sum([v for _,v in data],axis=0)>0)
    if len(occupied):
        for ax in list(axs.flat)[:len(data)]:
            ax.set_xlim(xe[max(0,occupied[:,0].min()-1)],xe[min(len(xe)-1,occupied[:,0].max()+2)])
            ax.set_ylim(ye[max(0,occupied[:,1].min()-1)],ye[min(len(ye)-1,occupied[:,1].max()+2)])
    fig.colorbar(im,ax=list(axs.flat)[:len(data)],label='Channel events per bin [%]');fig.suptitle(f'{LABELS[c]} | {e} MeV');finish(fig,path,show)

def projected_topology(sample,c,t):
    # full 9-dimensional counter retained on disk. Default heatmap projects p,n,d and total other clusters.
    result=Counter()
    for k,v in topology(sample,c,t).items():result[(k[0],k[1],k[2],sum(k[3:6]),*k[6:])]+=v
    return result

def global_order(samples,c,t,n_top=30):
    probs=[]
    for s in samples.values():
        a=projected_topology(s,c,t);n=sum(a.values())
        if n:probs.append({k:v/n for k,v in a.items()})
    if not probs:return []
    keys=set().union(*probs)
    return sorted(keys,key=lambda k:(-sum(p.get(k,0) for p in probs)/len(probs),k))[:n_top]

def plot_topologies(samples,c,e,t,order,path=None,show=False):
    data=[]
    for m in fd.ACTIVE_MODELS:
        if (m,e) not in samples:continue
        counter=projected_topology(samples[m,e],c,t);n=sum(counter.values())
        if n:data.append((m,[100*counter[k]/n for k in order]))
    if not data or not order:return
    v=np.array([a for _,a in data]);mx=v.max();rank=np.sort(v.max(axis=0));cap=min(mx,1.05*rank[-2]) if len(rank)>1 and rank[-2]>0 else mx
    norm=Normalize(0,max(cap,1e-12),clip=True);fig,ax=plt.subplots(figsize=(max(10,.66*len(order)),5.5));im=ax.imshow(v,aspect='auto',norm=norm,cmap='viridis')
    labels=[' '.join(f'{x}{s}' for s,x in zip(('p','n','d','cl','π+','π0','π−'),k) if x) or '0' for k in order]
    ax.set(xticks=range(len(order)),xticklabels=labels,yticks=range(len(data)),yticklabels=[m for m,_ in data],title=f'{LABELS[c]} | {e} MeV | baryon cut {t} MeV');ax.tick_params(axis='x',rotation=50)
    for i,j in np.ndindex(v.shape):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',fontsize=7,color='black' if norm(v[i,j])>.65 else 'white')
    fig.colorbar(im,ax=ax,label='Channel events [%]',extend='max' if mx>cap else 'neither');fig.tight_layout();finish(fig,path,show)
    if path is not None:
        import csv
        with Path(path).with_suffix('.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['model',*labels]);w.writerows((m,*a) for m,a in data)

MULT_OBS={'protons':lambda k:k[0],'neutrons':lambda k:k[1],'deuterons':lambda k:k[2],'other light clusters':lambda k:sum(k[3:6]),'free nucleons':lambda k:k[0]+k[1],'charged baryons':lambda k:k[0]+sum(k[2:6]),'nucleon equivalents':lambda k:sum(x*a for x,a in zip(k,(1,1,2,3,3,4))), 'π+':lambda k:k[6],'π0':lambda k:k[7],'π−':lambda k:k[8],'all pions':lambda k:sum(k[6:]),'all counted hadrons':lambda k:sum(k)}

def plot_multiplicities(samples,c,e,t,max_mult=10,path=None,show=False):
    data=[]
    for m in fd.ACTIVE_MODELS:
        if (m,e) not in samples:continue
        a=topology(samples[m,e],c,t);n=sum(a.values())
        if n:data.append((m,a,n))
    if not data:return
    fig,axs=plt.subplots(3,4,figsize=(16,10),sharex=True)
    for ax,(obs,func) in zip(axs.flat,MULT_OBS.items()):
        for i,(m,a,n) in enumerate(data):
            v=np.zeros(max_mult+1)
            for k,count in a.items():v[min(func(k),max_mult)]+=count
            p=v/n;color,ls=fd.STYLES[m];ax.errorbar(np.arange(max_mult+1)+(i-(len(data)-1)/2)*.07,p*100,yerr=np.sqrt(p*(1-p)/n)*100,color=color,marker='o',ls='none',ms=3,label=m)
        ax.set(title=obs,ylim=(0,None),xticks=range(max_mult+1),xticklabels=[*map(str,range(max_mult)),f'{max_mult}+']);ax.grid(alpha=.2)
    handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=6);fig.suptitle(f'{LABELS[c]} | {e} MeV | baryon KE cut {t} MeV',y=.95);fig.tight_layout(rect=(0,0,1,.91));finish(fig,path,show)

def plot_pn(samples,c,e,t,max_mult=10,path=None,show=False):
    data=[]
    for m in fd.ACTIVE_MODELS:
        if (m,e) not in samples:continue
        a=topology(samples[m,e],c,t);n=sum(a.values())
        if not n:continue
        v=np.zeros((max_mult+1,max_mult+1))
        for k,w in a.items():v[min(k[1],max_mult),min(k[0],max_mult)]+=w
        data.append((m,v*100/n))
    if not data:return
    maxima=np.sort(np.max(np.stack([v for _,v in data]),axis=0).ravel());mx=maxima[-1];cap=min(mx,1.05*maxima[-2]) if len(maxima)>1 and maxima[-2]>0 else mx
    fig,axs=plt.subplots(2,3,figsize=(12,8),sharex=True,sharey=True,layout='constrained');norm=Normalize(0,max(cap,1e-12),clip=True)
    for ax,(m,v) in zip(axs.flat,data):
        im=ax.imshow(v,origin='lower',norm=norm,cmap='viridis');ax.set(title=m,xlabel='Protons',ylabel='Neutrons',xticks=range(max_mult+1),yticks=range(max_mult+1),xticklabels=[*map(str,range(max_mult)),f'{max_mult}+'],yticklabels=[*map(str,range(max_mult)),f'{max_mult}+'])
    for ax in list(axs.flat)[len(data):]:ax.set_visible(False)
    fig.colorbar(im,ax=list(axs.flat)[:len(data)],label='Channel events [%]',extend='max' if mx>cap else 'neither');fig.suptitle(f'{LABELS[c]} | {e} MeV | baryon cut {t} MeV');finish(fig,path,show)
