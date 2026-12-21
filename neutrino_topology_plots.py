"""Plot compact migration caches; close all figures after exporting."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from neutrino_topology import LABELS,MODELS,normalize,ENERGY_EDGES,THRESHOLDS
STYLES=dict(zip(MODELS,[('black','-'),('red','-'),('blue','-'),('green','-'),('black','--'),('red','--')]))

def save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('.pdf','.png'): fig.savefig(path.with_suffix(ext),bbox_inches='tight',dpi=150)
    plt.close(fig)

def matrix_panel(results,flavour,threshold='inclusive',current='CC',typ='combined',norm='row',stat='count',reference=None,outdir='neutrino_outputs/plots'):
    key=f'{threshold}/{current}/{typ}/{stat}'
    mats={m:normalize(results[m,flavour][key],norm) for m in MODELS if (m,flavour) in results}
    if not mats: return
    if stat!='count' and any(np.any(results[m,flavour][key]<0) for m in mats):
        raise ValueError('negative weighted cells: probability plots are not valid')
    if reference is not None:
        if reference not in mats: return
        ref=mats[reference]; mats={m:v-ref for m,v in mats.items() if m!=reference}
    if not mats: return
    vals=np.concatenate([v[np.isfinite(v)] for v in mats.values()]); vmax=max(1.,float(np.max(np.abs(vals)))) if vals.size else 1.
    if reference is None and norm!='count': vmax=100.
    fig,axes=plt.subplots(2,3,figsize=(19,12),squeeze=False,layout='constrained')
    labs=LABELS.get(typ,['0','1','2','3','≥4'])
    for ax,(model,mat) in zip(axes.flat,mats.items()):
        im=ax.imshow(mat,cmap='RdBu_r' if reference else 'Blues',vmin=-vmax if reference else 0,vmax=vmax)
        ax.set(title=model,xticks=range(len(labs)),yticks=range(len(labs)),xticklabels=labs,yticklabels=labs,xlabel='Post-FSI',ylabel='Pre-FSI')
        ax.tick_params(axis='x',labelrotation=45)
        for i,j in np.ndindex(mat.shape):
            v=mat[i,j]
            if np.isfinite(v):
                txt=f'{v:.1f}' if norm!='count' else f'{v:.0f}'
                ax.text(j,i,txt,ha='center',va='center',fontsize=7,color='white' if abs(v)>vmax*.65 else 'black')
    for ax in list(axes.flat)[len(mats):]: ax.set_axis_off()
    fig.colorbar(im,ax=list(axes.flat),shrink=.65,label='Percentage points' if reference and norm!='count' else ('%' if norm!='count' else 'Counts'))
    fig.suptitle(f'{flavour} {current} | {threshold} | {typ} | {norm}'+(f' − {reference}' if reference else ''))
    save(fig,Path(outdir)/flavour/current/typ/f'{threshold}_{norm}_{stat}{"_minus_"+reference if reference else ""}')

def marginals(results,flavour,threshold='inclusive',current='CC',typ='combined',stat='count',outdir='neutrino_outputs/plots'):
    key=f'{threshold}/{current}/{typ}/{stat}'; labs=LABELS[typ]
    if not any((m,flavour) in results for m in MODELS): return
    fig,axes=plt.subplots(1,2,figsize=(15,5),sharey=True,layout='constrained')
    for m,(c,ls) in STYLES.items():
        if (m,flavour) not in results: continue
        a=results[m,flavour][key]; total=a.sum()
        if total<=0: continue
        for ax,v in zip(axes,(a.sum(axis=1),a.sum(axis=0))): ax.plot(range(len(labs)),100*v/total,color=c,ls=ls,marker='o',label=m)
    for ax,title in zip(axes,['Pre-FSI','Post-FSI']): ax.set(title=title,xticks=range(len(labs)),xticklabels=labs,ylabel='Fraction of events [%]'); ax.tick_params(axis='x',labelrotation=45)
    axes[1].legend(); fig.suptitle(f'{flavour} {current} | {threshold} | {typ}')
    save(fig,Path(outdir)/flavour/current/typ/f'{threshold}_marginals_{stat}')

def energy_migration(results,flavour,threshold='inclusive',current='CC',pre=(5,6,7,8),post=(0,1,2,3,4),outdir='neutrino_outputs/plots'):
    fig,ax=plt.subplots(figsize=(9,6),layout='constrained'); edges=ENERGY_EDGES[:-1]; x=(edges[:-1]+edges[1:])/2
    for m,(c,ls) in STYLES.items():
        if (m,flavour) not in results: continue
        a=results[m,flavour][f'{threshold}/{current}/energy/count'][:-1] # omit >=10 GeV overflow in plot
        den=a[:,list(pre),:].sum(axis=(1,2)); num=a[:,list(pre),:][:,:,list(post)].sum(axis=(1,2))
        p=np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
        err=np.sqrt(np.divide(p*(1-p),den,out=np.full(len(den),np.nan),where=den>0))
        ax.errorbar(x,100*p,yerr=100*err,color=c,ls=ls,marker='o',label=m)
    ax.set(xlabel='Neutrino energy [GeV]',ylabel='Migration probability [%]',title=f'{flavour} {current} | {threshold} | pion-containing → 0π',ylim=(0,100)); ax.legend()
    save(fig,Path(outdir)/flavour/current/'energy'/f'{threshold}_pion_to_0pi')

def mode_composition(results,flavour,threshold='inclusive',current='CC',outdir='neutrino_outputs/plots'):
    prefix=f'{threshold}/{current}/mode/'; models=[m for m in MODELS if (m,flavour) in results]
    if not models: return
    modes=sorted({k.split('/')[3] for m in models for k in results[m,flavour] if k.startswith(prefix) and k.endswith('/count')})
    if not modes: return
    fig,axes=plt.subplots(1,len(models),figsize=(3.3*len(models),5),sharey=True,squeeze=False,layout='constrained')
    for m,ax in zip(models,axes.flat):
        a=results[m,flavour]; total=a[f'{threshold}/{current}/combined/count'].sum(axis=0); bottom=np.zeros(9)
        for mode in modes:
            v=a.get(f'{prefix}{mode}/count',np.zeros((9,9))).sum(axis=0)
            pct=np.divide(v,total,out=np.zeros(9),where=total>0)*100
            ax.bar(range(9),pct,bottom=bottom,label=mode); bottom+=pct
        ax.set(title=m,xticks=range(9),xticklabels=LABELS['combined'],ylim=(0,100)); ax.tick_params(axis='x',labelrotation=90)
    axes[0,0].set_ylabel('Primary mechanism fraction [%]'); axes[0,-1].legend(fontsize=7); fig.suptitle(f'{flavour} {current} | {threshold} | post-FSI composition')
    save(fig,Path(outdir)/flavour/current/'mode'/threshold)

def pn_panel(results,flavour,threshold='inclusive',current='CC',stage='post',outdir='neutrino_outputs/plots'):
    models=[m for m in MODELS if (m,flavour) in results]
    if not models: return
    fig,axes=plt.subplots(2,3,figsize=(15,10),layout='constrained'); vmax=0; mats=[]
    for m in models:
        a=normalize(results[m,flavour][f'{threshold}/{current}/pn_{stage}/count'],'global'); mats.append(a)
        if np.any(np.isfinite(a)): vmax=max(vmax,np.nanmax(a))
    for ax,m,a in zip(axes.flat,models,mats):
        im=ax.imshow(a,cmap='Blues',vmin=0,vmax=max(1.,vmax)); ax.set(title=m,xlabel='Neutrons',ylabel='Protons',xticks=range(5),yticks=range(5),xticklabels=LABELS['proton'],yticklabels=LABELS['proton'])
        for i,j in np.ndindex(a.shape):
            if np.isfinite(a[i,j]): ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',color='white' if a[i,j]>.65*vmax else 'black')
    for ax in list(axes.flat)[len(models):]: ax.set_axis_off()
    fig.colorbar(im,ax=list(axes.flat),label='Fraction of events [%]',shrink=.65); fig.suptitle(f'{flavour} {current} | {threshold} | {stage}-FSI p/n multiplicity')
    save(fig,Path(outdir)/flavour/current/'pn'/f'{threshold}_{stage}')
