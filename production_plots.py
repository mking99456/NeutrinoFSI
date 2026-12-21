"""Load version-2 summaries and make publication-development plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import MODELS, ENERGIES
from plots import STYLES
from lads_reference import LADS_0MEV,LADS_0MEV_UL,LADS_SUM_0MEV,LADS_30MEV_239,default_scaling_mb,incl_scaling_mb,lads_xsec_for_keys

TABLE5=sorted(set().union(*(set(LADS_0MEV[e])|set(LADS_0MEV_UL[e]) for e in ENERGIES)),key=lambda k:(sum(k),-k[0],-k[2],-k[1]))

def label(k):
    p,n,d=k
    return ''.join((str(v) if v>1 else '')+s for v,s in [(p,'p'),(d,'d'),(n,'n')] if v)

def load_samples(out='production',allow_partial=False):
    import json
    samples={}
    for m in MODELS:
        for e in ENERGIES:
            paths=list(Path(out).glob(f'{m}_{e}.npz'))+list(Path(out).glob(f'{m}_{e}_partial.npz'))+list(Path(out).glob(f'{m}_{e}_test*.npz'))
            if not paths: print('Missing:',m,e); continue
            if len(paths)!=1: raise ValueError(f'Ambiguous results for {m} {e}: {paths}; use separate run directories')
            with np.load(paths[0],allow_pickle=False) as f:
                meta=json.loads(f['metadata'].item()); h={k:f[k].copy() for k in f.files if k!='metadata'}
            if meta.get('definition_version')!=2: raise ValueError(f'Reprocess with version 2: {paths[0]}')
            if meta['n_files_skipped'] and not allow_partial: print('Excluded partial:',m,e); continue
            if meta['n_files_skipped']: print('Included partial:',m,e,meta['n_files_skipped'],'files skipped')
            samples[m,e]=(meta,h)
    return samples

def topology_counts(meta,threshold=0,clean=False):
    from collections import Counter
    c=Counter()
    for key,n in meta['lads_legacy'][str(threshold)].items():
        p,nn,d,extra=map(int,key.split(','))
        if not clean or not extra: c[p,nn,d]+=n
    return c

def scale(m,e):
    # Reuse prior notebook prescription provisionally. Confirm versions independently.
    return incl_scaling_mb(e) if m.startswith('INCL') else default_scaling_mb()

def model_value(meta,m,e,keys=None,threshold=0,clean=False,mode='fraction',denominator='signal'):
    c=topology_counts(meta,threshold,clean); n=sum(c.values()) if keys is None else sum(c[k] for k in set(keys))
    if mode=='mb': N=meta['n_generated']; factor=scale(m,e)
    elif mode=='fraction':
        N=sum(c.values()) if denominator=='signal' else sum(c[k] for k in TABLE5) if denominator=='table5' else meta['n_abs'] if denominator=='absorption' else None
        factor=1.
    else: raise ValueError(mode)
    if N is None: raise ValueError(denominator)
    if not N: return np.nan,np.nan,n
    f=n/N
    if not 0<=f<=1: raise ValueError('Numerator not contained in denominator')
    return factor*f,factor*np.sqrt(f*(1-f)/N),n

def compare_energy(samples,keys,mode='fraction',clean=False,denominator='signal',title=None):
    if mode=='fraction' and denominator=='absorption': raise ValueError('LADS sum is not total inclusive absorption')
    fig,ax=plt.subplots(figsize=(8,5))
    y=[]; err=[]; ul=[]
    for e in ENERGIES:
        if keys is None: v,d=LADS_SUM_0MEV[e]
        else: v,_,d,_=lads_xsec_for_keys(e,keys)
        div=LADS_SUM_0MEV[e][0] if mode=='fraction' else 1
        y.append(v/div); err.append(d/div)
        ul.append(LADS_0MEV_UL[e].get(keys[0],np.nan)/div if keys and len(keys)==1 else np.nan)
    ax.errorbar(ENERGIES,y,yerr=err,fmt='ko',capsize=3,label='LADS (fixed sum for fractions)')
    u=np.isfinite(ul)
    if u.any(): ax.scatter(np.array(ENERGIES)[u],np.array(ul)[u],marker='v',facecolors='none',edgecolors='k',label='LADS upper limit')
    for m in MODELS:
        vals=[model_value(samples[m,e][0],m,e,keys,clean=clean,mode=mode,denominator=denominator)[:2] if (m,e) in samples else (np.nan,np.nan) for e in ENERGIES]
        v,d=np.array(vals).T
        if np.isfinite(v).any():
            color,ls=STYLES[m]; ax.errorbar(ENERGIES,v,yerr=d,marker='o',ms=3,color=color,ls=ls,label=m)
    ax.set(xlabel=r'Incident $\pi^+$ KE [MeV]',ylabel='Partial cross section [mb] (provisional scale)' if mode=='mb' else f'Channel / {denominator} (LADS / published sum)',title=title or ', '.join(map(label,keys or [])),ylim=(0,None),xticks=ENERGIES); ax.grid(alpha=.2); ax.legend(fontsize=8,ncol=2); fig.tight_layout(); return fig,ax

def compare_channels(samples,e,threshold=0,mode='fraction',clean=False,denominator='signal'):
    data=LADS_0MEV[e] if threshold==0 else LADS_30MEV_239 if (threshold,e)==(30,239) else None
    if data is None: raise ValueError('30 MeV data only at 239 MeV')
    if threshold and mode!='mb': raise ValueError('No published full 30 MeV sum in Table 3; use mb')
    if denominator=='absorption' and mode=='fraction': raise ValueError('LADS denominator is not inclusive absorption')
    upper=LADS_0MEV_UL[e] if threshold==0 else {}; keys=sorted(set(data)|set(upper),key=lambda k:(sum(k),-k[0],-k[2],-k[1]))
    fig,ax=plt.subplots(figsize=(max(10,len(keys)*.6),5.5)); x=np.arange(len(keys)); div=LADS_SUM_0MEV[e][0] if mode=='fraction' else 1
    ax.errorbar(x,[data.get(k,(np.nan,np.nan))[0]/div for k in keys],yerr=[data.get(k,(np.nan,np.nan))[1]/div for k in keys],fmt='ko',capsize=3,label='LADS')
    if upper: ax.scatter(x,[upper.get(k,np.nan)/div for k in keys],marker='v',facecolors='none',edgecolors='k',label='LADS upper limit')
    for i,m in enumerate(MODELS):
        if (m,e) not in samples: continue
        vals=[model_value(samples[m,e][0],m,e,[k],threshold,clean,mode,denominator)[:2] for k in keys]; v,d=np.array(vals).T; color,ls=STYLES[m]
        ax.errorbar(x+(i-3)*.09,v,yerr=d,fmt='o',ms=4,color=color,label=m)
    ax.set(xticks=x,xticklabels=list(map(label,keys)),ylabel='Partial cross section [mb] (provisional scale)' if mode=='mb' else f'Channel / {denominator} (LADS / published sum)',title=f'{e} MeV; particle threshold {threshold} MeV; '+('clean' if clean else 'inclusive projection'),ylim=(0,None)); ax.tick_params(axis='x',rotation=45); ax.legend(ncol=3,fontsize=8); ax.grid(axis='y',alpha=.2); fig.tight_layout(); return fig,ax

def ke_plot(samples,e,obs,threshold=0,normalization='shape',xmax=None):
    fig,ax=plt.subplots(figsize=(8,5)); diagnostics=[]
    for m in MODELS:
        if (m,e) not in samples: continue
        meta,h=samples[m,e]; key=f'{threshold}_{obs}'; c=h[key]; edges=h['edges']; f=meta['flow'][key]
        denom={'shape':c.sum(),'per_absorption':meta['n_abs'],'counts':1}[normalization]
        diagnostics.append(dict(model=m,entries=f['entries'],under=f['under'],over=f['over'],nonfinite=f['nonfinite'],lost_fraction=(f['under']+f['over']+f['nonfinite'])/f['entries'] if f['entries'] else np.nan))
        if not denom: continue
        v=c/denom if normalization=='counts' else c/denom/np.diff(edges); color,ls=STYLES[m]; ax.stairs(v,edges,color=color,ls=ls,label=m)
    ax.set(xlim=(0,xmax if xmax is not None else e+200),xlabel=obs.replace('_',' ')+' [MeV]',ylabel={'shape':'In-range probability density [1/MeV]','per_absorption':'Entries / absorption / MeV','counts':'Events / bin'}[normalization],title=f'{e} MeV; threshold {threshold} MeV'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); return fig,ax,pd.DataFrame(diagnostics)
