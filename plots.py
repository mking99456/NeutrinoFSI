"""Plot saved summaries, never re-read original ROOT files."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import MODELS, ENERGIES,load

STYLES={'hA2018':('0.4','--'),'hA2025':('k','-'),'hN2018':('tab:red','--'),
        'hN2025':('tab:red','-'),'INCLv5':('tab:blue','--'),'INCLv6':('tab:blue','-'),
        'G4':('tab:green','-')}

def read_lads():
    p=Path(__file__).with_name('lads_table5.txt')
    rows=[]
    for line in p.read_text().splitlines():
        if line.startswith('#') or line.startswith('channel'): continue
        ch,*vals=line.split()
        for en, val in zip(ENERGIES,vals):
            if val=='-': v=err=upper=np.nan
            elif val.startswith('<'): v=err=np.nan; upper=float(val[1:])
            else: v,err=map(float,val.split(':')); upper=np.nan
            rows.append((ch,en,v,err,upper))
    return pd.DataFrame(rows,columns=['channel','energy','mb','err','upper'])


def parse_channel(ch):
    d={'p':0,'n':0,'d':0}
    parts=re.findall(r'(\d*)([pnd])',ch)
    if ''.join(a+b for a,b in parts)!=ch or not parts: raise ValueError(ch)
    for n,k in parts: d[k]+=int(n or 1)
    return d['p'],d['n'],d['d'],0


def summary(models=MODELS,energies=ENERGIES,out='results',suffix=''):
    rows=[]
    for m in models:
        for e in energies:
            try: meta,_=load(m,e,out,suffix)
            except FileNotFoundError: continue
            rows.append(dict(model=m,energy=e,generated=meta['n_generated'],absorption=meta['n_abs'],
                             abs_fraction=meta['n_abs']/meta['n_generated'],lads0=meta['n_lads']['0'],
                             lads30=meta['n_lads']['30'],abs_with_pion=meta['abs_with_pion'],
                             bad_nucleon_particles=meta['bad_nucleon_particles'],complete=meta['complete']))
    return pd.DataFrame(rows)


def model_channel(meta,ch,threshold=0,denominator='lads'):
    counts=meta['topologies'][str(threshold)]
    key=','.join(map(str,parse_channel(ch)))
    n=counts.get(key,0)
    N=meta['n_lads'][str(threshold)] if denominator=='lads' else meta['n_abs']
    return n,N


def plot_lads(channels,models=MODELS,energies=ENERGIES,out='results',suffix='',mode='fraction'):
    """fraction = sigma_ch / measured LADS sum; data errors numerator-only (no covariance).
    data_scaled_mb = model conditional fraction times LADS measured sum (shape only).
    No absolute generator XS is inferred from ginuke event counts.
    """
    if mode not in ('fraction','data_scaled_mb'): raise ValueError(mode)
    data=read_lads(); sums=data[data.channel=='sum'].set_index('energy').mb
    fig,axes=plt.subplots((len(channels)+1)//2,2,figsize=(11,3.8*((len(channels)+1)//2)),squeeze=False)
    for ax,ch in zip(axes.flat,channels):
        d=data[(data.channel==ch)&data.energy.isin(energies)].copy()
        scale=d.energy.map(sums).to_numpy() if mode=='fraction' else np.ones(len(d))
        ax.errorbar(d.energy,d.mb/scale,yerr=d.err/scale,fmt='ko',capsize=3,label='LADS (numerator errors)' if mode=='fraction' else 'LADS')
        u=np.isfinite(d.upper); ax.scatter(d.energy[u],(d.upper/scale)[u],marker='v',facecolors='none',edgecolors='k',label='LADS upper limit' if u.any() else None)
        for m in models:
            y=[]
            for en in energies:
                try: meta,_=load(m,en,out,suffix)
                except FileNotFoundError: y.append(np.nan); continue
                n,N=model_channel(meta,ch)
                y.append(n/N*(sums.loc[en] if mode=='data_scaled_mb' else 1) if N else np.nan)
            if np.isfinite(y).any():
                color,ls=STYLES[m]; ax.plot(energies,y,marker='.',color=color,ls=ls,label=m)
        ax.set(title=ch,xlabel=r'Incident $\pi^+$ KE [MeV]',ylabel='Channel / LADS-like absorption' if mode=='fraction' else 'Data-scaled partial XS [mb]')
        ax.set_ylim(bottom=0); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(channels):]: ax.set_visible(False)
    axes.flat[0].legend(fontsize=8,ncol=2); fig.tight_layout(); return fig,axes


def plot_multiplicity(energy,threshold=0,models=MODELS,out='results',suffix='',max_mult=12):
    """LADS-like sample, multiplicity counts p+n+d; X counted separately, no silent merging."""
    fig,ax=plt.subplots(figsize=(8,5))
    for m in models:
        try: meta,_=load(m,energy,out,suffix)
        except FileNotFoundError: continue
        N=meta['n_lads'][str(threshold)]
        if not N: continue
        counts=np.zeros(max_mult+2)
        for key,n in meta['topologies'][str(threshold)].items():
            p,nn,d,x=map(int,key.split(','))
            if x: continue # not silently assigned to p+n+d-only multiplicity
            counts[min(p+nn+d,max_mult+1)]+=n
        color,ls=STYLES[m]; ax.step(np.arange(len(counts)),counts/N,where='mid',label=m,color=color,ls=ls)
    ax.set(xlabel='Exclusive p+n+d multiplicity (d counts as one)',ylabel='Fraction of LADS-like sample',title=f'{energy} MeV, threshold {threshold} MeV; X excluded from numerator')
    ax.set_xticks(range(max_mult+2),[str(i) for i in range(max_mult+1)]+[f'>{max_mult}']); ax.legend(); fig.tight_layout(); return fig,ax


def plot_ke(energy,obs,threshold=0,models=MODELS,out='results',suffix='',xmax=None,normalization='shape'):
    if normalization not in ('shape','per_absorption','counts'): raise ValueError(normalization)
    fig,ax=plt.subplots(figsize=(8,5))
    for m in models:
        try: meta,h=load(m,energy,out,suffix)
        except FileNotFoundError: continue
        key=f'{threshold}_{obs}'; edges=h['edges']; c=h[key]; flow=meta['flow'][key]
        if flow['under'] or flow['over'] or flow['nonfinite']:
            print(m,key,'flow:',flow)
        denom={'shape':c.sum(),'per_absorption':meta['n_abs'],'counts':1}[normalization]
        if not denom: continue
        vals=c/denom if normalization=='counts' else c/denom/np.diff(edges)
        color,ls=STYLES[m]; ax.stairs(vals,edges,color=color,linestyle=ls,label=m)
    ax.set(xlabel=f'{obs.replace("_"," ")} [MeV]',ylabel={'shape':'In-range probability density [MeV$^{-1}$]','per_absorption':'Entries / absorption / MeV','counts':'Events / bin'}[normalization],title=f'{energy} MeV incident pion; threshold {threshold} MeV',xlim=(0,xmax or energy+200))
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); return fig,ax


def plot_multiplicity_vs_energy(models=MODELS,energies=ENERGIES,out='results',suffix='',multiplicities=(2,3,4,5,6)):
    """Fig. 10-style grouping: data sums detected channels only; upper limits and missing omitted.
    Data error bars are illustrative numerator quadrature, not a published covariance.
    """
    data=read_lads(); sums=data[data.channel=='sum'].set_index('energy').mb
    data=data[data.channel!='sum'].copy(); data['mult']=[sum(parse_channel(x)[:3]) for x in data.channel]
    fig,axes=plt.subplots((len(multiplicities)+1)//2,2,figsize=(11,3.5*((len(multiplicities)+1)//2)),squeeze=False)
    for ax,k in zip(axes.flat,multiplicities):
        y=[];err=[]
        for e in energies:
            d=data[(data.mult==k)&(data.energy==e)&data.mb.notna()]
            y.append(d.mb.sum()/sums.loc[e] if len(d) else np.nan)
            err.append(np.sqrt(np.sum(d.err**2))/sums.loc[e] if len(d) else np.nan)
        ax.errorbar(energies,y,yerr=err,fmt='ko',capsize=3,label='LADS detected channels only')
        for m in models:
            vals=[]
            for e in energies:
                try: meta,_=load(m,e,out,suffix)
                except FileNotFoundError: vals.append(np.nan); continue
                N=meta['n_lads']['0']; n=0
                for key,v in meta['topologies']['0'].items():
                    p,nn,d,x=map(int,key.split(','))
                    if x==0 and p+nn+d==k: n+=v
                vals.append(n/N if N else np.nan)
            if np.isfinite(vals).any():
                color,ls=STYLES[m]; ax.plot(energies,vals,marker='.',color=color,ls=ls,label=m)
        ax.set(title=f'{k} final-state particles',xlabel='Incident pion KE [MeV]',ylabel='Fraction of LADS-like sample',ylim=(0,None)); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(multiplicities):]: ax.set_visible(False)
    axes.flat[0].legend(fontsize=8,ncol=2); fig.tight_layout(); return fig,axes
