"""Plot the visible/all-hadron supplementary caches only; no ROOT access. CLI: python neutrino_kinematics_plots.py --help."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from neutrino_topology import MODELS, LABELS
from neutrino_topology_plots import STYLES
from neutrino_hadron_kinematics import VARIABLES, HAD_VARS, MU_VARS, COHORTS, load_results, shift_edges

DEFAULT_VARIABLES=HAD_VARS


def save(fig,path,formats=('pdf','png')):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    try:
        for ext in formats: fig.savefig(path.with_suffix('.'+ext),dpi=150,bbox_inches='tight')
    finally: plt.close(fig)


def row_normalize(a):
    a=np.asarray(a,float); den=a.sum(axis=1,keepdims=True)
    return np.divide(100*a,den,out=np.full_like(a,np.nan),where=den>0)


def models_for(results,flavour): return [m for m in MODELS if (m,flavour) in results]


def ticks(edges):
    # Categorical positions with explicit missing/undefined and tails.
    n=len(edges)-1; ids=np.unique(np.linspace(0,n-1,6).round().astype(int)); centers=(edges[:-1]+edges[1:])/2
    return [0,1,2,*list(ids+3),n+3],['No h','Undef.','Under',*[f'{centers[k]:.2g}' for k in ids],'Over']


def path_for(out,flavour,th,cohort,name,kind): return Path(out)/flavour/'CC'/th/cohort/name/kind


def matrix_panel(results,flavour,threshold,cohort,name,reference=None,outdir='kinematic_plots',formats=('pdf','png'),norm='row'):
    key=f'{threshold}/{cohort}/{name}/matrix'; label,units,e=VARIABLES[name]
    if norm not in ('row','count'): raise ValueError('norm must be row or count')
    if reference is not None and norm != 'row': raise ValueError('reference differences are supported for row normalization only')
    models=models_for(results,flavour)
    mats={m:(row_normalize(results[m,flavour][key]) if norm=='row' else results[m,flavour][key]) for m in models}
    if reference is not None:
        if reference not in mats: raise ValueError(f'missing reference {reference}')
        ref=mats[reference]; mats={m:v-ref for m,v in mats.items() if m!=reference}
    if not mats: return
    vmax=100. if norm=='row' else max(1.,max(float(v.max()) for v in mats.values()))
    if reference:
        vmax=max([1.]+[float(np.max(np.abs(v[np.isfinite(v)]))) for v in mats.values() if np.any(np.isfinite(v))])
    fig,axes=plt.subplots(2,3,figsize=(18,11),layout='constrained'); pos,labs=ticks(e)
    cmap=plt.get_cmap('RdBu_r' if reference else 'Blues').copy(); cmap.set_bad('#dddddd')
    for ax,(m,v) in zip(axes.flat,mats.items()):
        im=ax.imshow(v,origin='lower',interpolation='nearest',aspect='equal',cmap=cmap,vmin=-vmax if reference else 0,vmax=vmax)
        ax.plot([2.5,len(e)+1.5],[2.5,len(e)+1.5],color='gray',lw=.7,ls='--')
        for q in (1.5,2.5,len(e)+1.5): ax.axvline(q,color='gray',lw=.55); ax.axhline(q,color='gray',lw=.55)
        ax.set(title=m,xticks=pos,yticks=pos,xticklabels=labs,yticklabels=labs,xlabel=f'Post-FSI [{units}]',ylabel=f'Pre-FSI [{units}]'); ax.tick_params(axis='x',labelrotation=45,labelsize=8); ax.tick_params(axis='y',labelsize=8)
    for ax in list(axes.flat)[len(mats):]: ax.set_axis_off()
    color_label = 'Difference [percentage points]' if reference else ('P(post | pre) [%]' if norm=='row' else 'Unweighted MC events / cell')
    fig.colorbar(im,ax=list(axes.flat),shrink=.7,label=color_label)
    note = 'Grey = undefined conditional row; No h (no selected hadron) / Undef. / flow bins included in normalization' if norm=='row' else 'Absolute unweighted event counts; No h (no selected hadron) / Undef. / flow bins retained'
    fig.suptitle(f'{flavour} CC | {threshold} | {cohort} | {label}'+(f' − {reference}' if reference else '')+'\n'+note)
    save(fig,path_for(outdir,flavour,threshold,cohort,name,'row_minus_'+reference if reference else norm),formats)


def marginals(results,flavour,threshold,cohort,name,outdir='kinematic_plots',formats=('pdf','png')):
    label,units,e=VARIABLES[name]; key=f'{threshold}/{cohort}/{name}/matrix'
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained',gridspec_kw={'height_ratios':[3,1]})
    for m in models_for(results,flavour):
        c,ls=STYLES[m]; mat=results[m,flavour][key]; den=mat.sum()
        if not den: continue
        for j,v in enumerate((mat.sum(axis=1),mat.sum(axis=0))):
            pct=100*v/den; axes[0,j].stairs(pct[3:-1],e,label=m,color=c,linestyle=ls)
            axes[1,j].plot(range(4),pct[[0,1,2,-1]],marker='o',ls=ls,color=c)
    for j,s in enumerate(('Pre-FSI','Post-FSI')):
        axes[0,j].set(title=s,xlabel=f'{label} [{units}]',ylabel='Fraction of cohort / bin [%]'); axes[1,j].set(xticks=range(4),xticklabels=['No hadron','Undefined','Underflow','Overflow'],ylabel='Fraction [%]'); axes[0,j].legend(fontsize=8)
    fig.suptitle(f'{flavour} CC | {threshold} | {cohort} | all cohort events in denominator')
    save(fig,path_for(outdir,flavour,threshold,cohort,name,'marginals'),formats)


def shifts(results,flavour,threshold,cohort,name,outdir='kinematic_plots',formats=('pdf','png')):
    label,units,e=VARIABLES[name]; se=shift_edges(name); centers=(e[:-1]+e[1:])/2; key=f'{threshold}/{cohort}/{name}'
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for m in models_for(results,flavour):
        c,ls=STYLES[m]; a=results[m,flavour]; n=a[key+'/shift_n']; hist=a[key+'/shift']; total=hist.sum(); cohort_n=a[key+'/n'][0] if key+'/n' in a else a[f'{threshold}/{cohort}/n'][0]
        if not total: continue
        mean=np.divide(a[key+'/shift_sum'],n,out=np.full(len(n),np.nan),where=n>0)
        rms=np.sqrt(np.divide(a[key+'/shift_sum2'],n,out=np.full(len(n),np.nan),where=n>0))
        frac=100*total/cohort_n if cohort_n else 0
        axes[0].stairs(100*hist[3:-1]/total,se,color=c,linestyle=ls,label=f'{m} ({frac:.1f}% paired; tails {100*(hist[2]+hist[-1])/total:.1f}%)')
        axes[1].plot(centers,mean[3:-1],color=c,ls=ls,label=m); axes[2].plot(centers,rms[3:-1],color=c,ls=ls,label=m)
    axes[0].set(xlabel=f'Post − pre [{units}]',ylabel='Fraction of valid pairs / bin [%]'); axes[1].set(xlabel=f'Pre-FSI [{units}]',ylabel=f'Mean shift [{units}]'); axes[2].set(xlabel=f'Pre-FSI [{units}]',ylabel=f'RMS shift (not standard deviation) [{units}]'); axes[1].axhline(0,color='gray',lw=.7)
    for ax in axes: ax.legend(fontsize=7)
    fig.suptitle(f'{flavour} CC | {threshold} | {cohort} | {label}\nShift summaries condition on defined values at both stages')
    save(fig,path_for(outdir,flavour,threshold,cohort,name,'shifts'),formats)


