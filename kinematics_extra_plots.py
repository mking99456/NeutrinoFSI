"""Plots for supplementary kinematics NPZ files. No ROOT input is read here."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from analysis import MODELS, ENERGIES
from kinematics_extra import HA, PAIRS

LABELS={'tot_p_ke':'Total proton KE','lead_p_ke':'Leading proton KE','tot_n_ke':'Total neutron KE','lead_n_ke':'Leading neutron KE','tot_pn_ke':'Total free-nucleon KE','tot_had_ke':'Total hadronic KE','visible_ke':'Visible KE','tot_had_ke_legacy':'Total hadronic KE (legacy)','visible_ke_legacy':'Visible KE (legacy)'}
GENERATOR_STYLE={
    'hA2018':('black','--'),
    'hA2025':('black','-'),
    'hN2018':('red','--'),
    'hN2025':('red','-'),
    'INCLv5':('blue','--'),
    'INCLv6':('blue','-'),
    'G4':('green','-'),
}
LABELS['nucleon_mult']='Outgoing free-nucleon multiplicity'

def default_xmax(e):
    return e+400

BRANCH_STYLE={
    'All':('black','-'),
    'QD':('magenta','-'),
    'MN':('orange','-'),
    'Unknown':('0.5',':'),
}


def load_extra(out,allow_partial=False):
    samples={}
    for m in MODELS:
        for e in ENERGIES:
            path=Path(out)/f'{m}_{e}.npz'
            if not path.exists(): continue
            with np.load(path,allow_pickle=False) as f:
                meta=json.loads(f['metadata'].item())
                if meta.get('extension_version') not in (1,2): raise ValueError(f'Wrong schema: {path}')
                if meta['n_files_skipped'] and not allow_partial:
                    print('Excluded partial ginuke sample:',m,e); continue
                samples[m,e]=(meta,{k:f[k].copy() for k in f.files if k!='metadata'})
    return samples


def summary_extra(samples):
    rows=[]
    for (m,e),(meta,h) in samples.items():
        bc=meta['branch_counts']; na=meta['n_abs']; isha=m in HA
        rows.append(dict(model=m,energy=e,generated=meta['n_generated'],absorption=na,files=meta['n_files_attempted']-meta['n_files_skipped'],skipped=meta['n_files_skipped'],QD=bc.get('QD',0) if isha else np.nan,MN=bc.get('MN',0) if isha else np.nan,Unknown=bc.get('Unknown',0) if isha else np.nan,qd_fraction=bc.get('QD',0)/na if na and isha else np.nan,tag_coverage=(bc.get('QD',0)+bc.get('MN',0))/na if na and isha else np.nan,status=meta['status_counts']))
    return pd.DataFrame(rows)


def compare_base(extra,base):
    """Exact count comparison only for identical successfully processed file lists."""
    rows=[]
    for key,(m,h) in extra.items():
        if key not in base: continue
        bm,bh=base[key]; same=set(m['files'])==set(bm['files'])
        if not same: rows.append(dict(model=key[0],energy=key[1],same_files=False,histograms_match=None)); continue
        oks=[np.array_equal(h['All__'+k],bh[k]) for k in bm['flow']]
        rows.append(dict(model=key[0],energy=key[1],same_files=True,histograms_match=all(oks),n_generated_match=m['n_generated']==bm['n_generated'],n_abs_match=m['n_abs']==bm['n_abs']))
    return pd.DataFrame(rows)


def _pair_axes(h,pair):
    return h.get(f'edges_x__{pair}',h['edges2']),h.get(f'edges_y__{pair}',h['edges2'])


def _norm(meta,h,key,group,mode):
    c=h[group+'__'+key]
    if mode=='counts': return c.astype(float)
    if mode=='shape': den=c.sum()
    elif mode=='inclusive_shape': den=h['All__'+key].sum()
    elif mode=='per_absorption': den=meta['n_abs']
    else: raise ValueError(mode)
    if not den: return np.zeros_like(c,dtype=float)
    if c.ndim==2:
        x,y=_pair_axes(h,key.split('_2d_',1)[1]); return c/den/(np.diff(x)[:,None]*np.diff(y)[None,:])
    return c/den/np.diff(h['edges'])


def _ylabel(mode,dim=1):
    return {'counts':'Entries / bin','shape':f'Unit-area density [MeV$^{{-{dim}}}$]','inclusive_shape':f'Entries / inclusive in-range entries / MeV$^{dim}$','per_absorption':f'Entries / inclusive absorption / MeV$^{dim}$'}[mode]


def qd_overlay(samples,e,obs,threshold=0,normalization='inclusive_shape',models=MODELS,xmax=None):
    """Other models inclusive; split hA on the SAME inclusive denominator by default."""
    fig,ax=plt.subplots(figsize=(9,5.5)); rows=[]; key=f'{threshold}_{obs}'
    for model in models:
        if (model,e) not in samples: continue
        meta,h=samples[model,e]; color,ls=GENERATOR_STYLE.get(model,('0.25','-'))
        groups=['All']+(['QD','MN','Unknown'] if model in HA else [])
        for g in groups:
            c=h[g+'__'+key]; fl=meta['flow'][g][key]
            rows.append(dict(model=model,group=g,entries=fl['entries'],in_range=int(c.sum()),missing=fl['missing'],nonfinite=fl['nonfinite'],out_of_range=fl['out_of_range']))
            if not c.sum(): continue
            if g=='All':
                linecolor, style = color, ls
                linewidth, alpha = 2.2, 1.0
            else:
                linecolor, style = BRANCH_STYLE[g]
                if g in ('QD','MN'): style = ls
                linewidth = 2.2 if g in ('QD','MN') else 1.6
                alpha = 1.0 if g != 'Unknown' else 0.75
            label=model if model not in HA else f'{model} {g}'
            ax.stairs(
                _norm(meta,h,key,g,normalization),
                h['edges'],
                color=linecolor,
                linestyle=style,
                linewidth=linewidth,
                alpha=alpha,
                label=label,
            )
    ax.set(xlim=(0,default_xmax(e) if xmax is None else xmax),xlabel=LABELS.get(obs,obs)+' [MeV]',ylabel=_ylabel(normalization),title=f'{e} MeV | particle threshold {threshold} MeV')
    if ax.get_legend_handles_labels()[0]: ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.2); fig.tight_layout(); return fig,ax,pd.DataFrame(rows)


def qd_panels(samples,e,obs,threshold=0,normalization='inclusive_shape',xmax=None):
    """Separate hA versions, using same branch colors in both panels."""
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharex=True,sharey=True); rows=[]
    key=f'{threshold}_{obs}'
    for model,ax in zip(HA,axes):
        if (model,e) not in samples: ax.set_title(f'{model}: unavailable'); continue
        m,h=samples[model,e]
        for g,(color,ls) in BRANCH_STYLE.items():
            c=h[g+'__'+key]; fl=m['flow'][g][key]; rows.append(dict(model=model,group=g,in_range=int(c.sum()),**fl))
            if c.sum():
                linewidth = 2.3 if g in ('All','QD','MN') else 1.6
                alpha = 1.0 if g != 'Unknown' else 0.75
                ax.stairs(
                    _norm(m,h,key,g,normalization),
                    h['edges'],
                    color=color,
                    linestyle=ls,
                    linewidth=linewidth,
                    alpha=alpha,
                    label=g,
                )
        ax.set_title(f'{model} | verified tags {(m["branch_counts"].get("QD",0)+m["branch_counts"].get("MN",0))/max(1,m["n_abs"]):.2%}')
        ax.set_xlim(0,default_xmax(e) if xmax is None else xmax); ax.set_xlabel(LABELS.get(obs,obs)+' [MeV]'); ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]: ax.legend()
    axes[0].set_ylabel(_ylabel(normalization)); fig.suptitle(f'{e} MeV | threshold {threshold} MeV'); fig.tight_layout(); return fig,axes,pd.DataFrame(rows)


def heatmaps(samples,e,pair='lead_p_vs_visible',threshold=0,normalization='shape',panels=None,xmax=None,ymax=None,log=True,xmin=0,ymin=None):
    """Shared color scale; stored [xbin,ybin], including non-square binning."""
    if panels is None: panels=[(m,'All') for m in MODELS if (m,e) in samples]
    key=f'{threshold}_2d_{pair}'; xobs,yobs=PAIRS[pair]; mult=yobs=='nucleon_mult'
    xmax=default_xmax(e) if xmax is None else xmax
    ymax=(15.5 if mult else default_xmax(e)) if ymax is None else ymax
    ymin=(-.5 if mult else 0) if ymin is None else ymin
    data=[]; rows=[]; absent=[]
    for model,g in panels:
        if (model,e) not in samples: continue
        m,h=samples[model,e]
        if g+'__'+key not in h:
            absent.append(f'{model} {g}'); continue
        c=h[g+'__'+key]; xe,ye=_pair_axes(h,pair); v=_norm(m,h,key,g,normalization); fl=m['flow'][g][key]
        crop=((xe[:-1]<xmax)&(xe[1:]>xmin))[:,None]&((ye[:-1]<ymax)&(ye[1:]>ymin))[None,:]
        data.append((model,g,v,xe,ye,crop)); rows.append(dict(model=model,group=g,in_range=int(c.sum()),display_bins=int(c[crop].sum()),**fl))
    if absent: print(f'{pair}: histogram not stored for '+', '.join(absent))
    if not data: raise ValueError(f'No available panels for {pair} at {e} MeV; new pairs require a supplemental v2 pass')
    positive=np.concatenate([v[crop & (v>0)] for _,_,v,_,_,crop in data]); vmax=positive.max() if len(positive) else 1.
    vmin=positive.min() if len(positive) else 1e-6
    norm=LogNorm(vmin=min(vmin,vmax/10),vmax=vmax) if log else Normalize(0,vmax)
    ncol=min(3,len(data)); nrow=int(np.ceil(len(data)/ncol)); fig,axs=plt.subplots(nrow,ncol,figsize=(4.4*ncol,4.1*nrow),sharex=True,sharey=True,squeeze=False,layout='constrained')
    for ax,(model,g,v,xe,ye,crop) in zip(axs.flat,data):
        im=ax.pcolormesh(xe,ye,np.ma.masked_less_equal(v.T,0),norm=norm,cmap='viridis',shading='flat')
        if pair in ('lead_p_vs_visible','lead_p_vs_tot_pn','lead_p_vs_tot_had','visible_vs_tot_had','tot_n_vs_tot_had'):
            lo=max(xmin,ymin); hi=min(xmax,ymax)
            if hi>lo: ax.plot([lo,hi],[lo,hi],color='white',linestyle=':',alpha=.75,linewidth=1)
        ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),title=f'{model} {g}',xlabel=LABELS[xobs]+' [MeV]',ylabel=LABELS[yobs]+('' if mult else ' [MeV]'))
        if mult:
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        elif xmax-xmin==ymax-ymin: ax.set_aspect('equal',adjustable='box')
        if not np.any(v[crop]>0): ax.text(.5,.5,'No entries in view',ha='center',va='center',transform=ax.transAxes)
    for ax in list(axs.flat)[len(data):]: ax.set_visible(False)
    color_label=_ylabel(normalization,2)
    if mult and normalization!='counts': color_label=_ylabel(normalization,1)+' / multiplicity bin'
    fig.colorbar(im,ax=list(axs.flat)[:len(data)],label=color_label,shrink=.85)
    fig.suptitle(f'Pion absorption | {e} MeV | threshold {threshold} MeV | {normalization}')
    return fig,axs,pd.DataFrame(rows)


def has_pair(samples,e,pair,threshold=0,models=MODELS):
    key=f'All__{threshold}_2d_{pair}'
    return any((m,e) in samples and key in samples[m,e][1] for m in models)


def compare_production_runs(runs,e,obs,threshold=0,normalization='shape',xmax=None,models=MODELS,log=False):
    """Side-by-side inclusive Version 2 summaries, common axes; no independence assumed."""
    if not runs: raise ValueError('No production runs supplied')
    fig,axs=plt.subplots(1,len(runs),figsize=(6*len(runs),4.5),sharex=True,sharey=True,squeeze=False,layout='constrained')
    rows=[]; key=f'{threshold}_{obs}'
    for ax,(name,samples) in zip(axs.flat,runs.items()):
        for m in models:
            if (m,e) not in samples: continue
            meta,h=samples[m,e]; c=h[key]; edges=h['edges']; total=int(c.sum())
            den={'shape':total,'per_absorption':meta['n_abs'],'counts':1}[normalization]
            rows.append(dict(run=name,model=m,energy=e,generated=meta['n_generated'],absorption=meta['n_abs'],in_range=total))
            if den and total:
                color,ls=GENERATOR_STYLE[m]; v=c/den if normalization=='counts' else c/den/np.diff(edges)
                ax.stairs(v,edges,color=color,ls=ls,label=m)
        ax.set(title=name,xlabel=LABELS.get(obs,obs)+' [MeV]',xlim=(0,default_xmax(e) if xmax is None else xmax)); ax.grid(alpha=.2)
        if log and ax.get_legend_handles_labels()[0]: ax.set_yscale('log')
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        else: ax.text(.5,.5,'No available samples',transform=ax.transAxes,ha='center')
    axs[0,0].set_ylabel(_ylabel(normalization)); fig.suptitle(f'{e} MeV | threshold {threshold} MeV')
    return fig,axs,pd.DataFrame(rows)
