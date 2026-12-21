"""Plot notebook 10 caches only; no ROOT access. CLI: python neutrino_kinematics_plots.py --help."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from neutrino_topology import MODELS, LABELS
from neutrino_topology_plots import STYLES
from neutrino_kinematics import VARIABLES, HAD_VARS, MU_VARS, COHORTS, load_results, shift_edges

DEFAULT_VARIABLES=('lead_pt','lead_pl','lead_pz','total_pt','total_pl','total_pz',
                   'lead_dpt','lead_dalpha','lead_dphi','lead_cal_pn','lead_cal_pl',
                   'lead_cal_alpha3d','lead_cal_phi3d','total_dpt','total_cal_pn','lead_true_pn','total_true_pn')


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
    return [0,1,2,*list(ids+3),n+3],['No p','Undef.','Under',*[f'{centers[k]:.2g}' for k in ids],'Over']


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
    note = 'Grey = undefined conditional row; No p / Undef. / flow bins included in normalization' if norm=='row' else 'Absolute unweighted event counts; No p / Undef. / flow bins retained'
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
        axes[0,j].set(title=s,xlabel=f'{label} [{units}]',ylabel='Fraction of cohort / bin [%]'); axes[1,j].set(xticks=range(4),xticklabels=['No proton','Undefined','Underflow','Overflow'],ylabel='Fraction [%]'); axes[0,j].legend(fontsize=8)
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


# Pre/post selections are topology masks applied to the same primary muon.
MU_SELECTIONS={'CC0pi':[0,1,2,3,4], 'CC1p0pi':[1], 'CC2plusp0pi':[2,3,4], 'CC1piPlus':[5]}

def muon_spectra(results,flavour,threshold,name,selection='CC0pi',outdir='kinematic_plots',formats=('pdf','png'),norm='cc'):
    """CC-normalized or independently shape-normalized visible-range spectra.

    Shape mode divides each model/stage by its own in-range selected count.
    Selection rate and fraction outside the plotted range remain in the legend.
    """
    if norm not in ('cc','shape'): raise ValueError('norm must be cc or shape')
    label,units,e=VARIABLES[name]; ids=MU_SELECTIONS[selection]
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained',sharey=True)
    for m in models_for(results,flavour):
        c,ls=STYLES[m]; a=results[m,flavour][f'{threshold}/muon/{name}']; den=a.sum()
        if not den: continue
        for ax,v in zip(axes,(a[ids,:,:].sum(axis=(0,1)),a[:,ids,:].sum(axis=(0,1)))):
            selected=v.sum(); visible=v[3:-1].sum()
            scale=den if norm=='cc' else visible
            outside=100*(selected-visible)/selected if selected else np.nan
            legend=f'{m} (sel {100*selected/den:.1f}% of CC; outside {outside:.2g}% of sel)'
            if not scale:
                ax.plot([],[],color=c,linestyle=ls,label=legend+'; no in-range events')
                continue
            ax.stairs(100*v[3:-1]/scale,e,color=c,linestyle=ls,label=legend)
    ylabel='Fraction of all CC events / bin [%]' if norm=='cc' else 'Fraction of in-range selected events / bin [%]'
    for ax,stage in zip(axes,('Pre-FSI selection','Post-FSI selection')):
        ax.set(title=stage,xlabel=f'{label} [{units}]',ylabel=ylabel); ax.legend(fontsize=7)
    fig.suptitle(f'{flavour} CC | {threshold} | {selection} | same muon, changing hadron selection\n'+('CC-normalized' if norm=='cc' else 'Shape-normalized independently per model and stage (in-range bins sum to 100%)'))
    suffix='_spectra' if norm=='cc' else '_spectra_shape'
    save(fig,Path(outdir)/flavour/'CC'/threshold/'muon'/name/f'{selection}{suffix}',formats)


TRANSITIONS={'1piPlus_to_0pi':([5],list(range(5))), '1p0pi_to_1p0pi':([1],[1]),
             '1p0pi_to_0p0pi':([1],[0]), '1p0pi_to_2plusp0pi':([1],[2,3,4]),
             '0pi_to_pion':(list(range(5)),[5,6,7,8])}

def muon_transition(results,flavour,threshold,name,transition,outdir='kinematic_plots',formats=('pdf','png')):
    pre,post=TRANSITIONS[transition]; label,units,e=VARIABLES[name]; centers=(e[:-1]+e[1:])/2
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for m in models_for(results,flavour):
        c,ls=STYLES[m]; a=results[m,flavour][f'{threshold}/muon/{name}']; den=a[pre,:,:].sum(axis=(0,1)); num=a[pre,:,:][:,post,:].sum(axis=(0,1))
        p=np.divide(num,den,out=np.full(len(den),np.nan),where=den>0); err=np.sqrt(np.divide(p*(1-p),den,out=np.full(len(den),np.nan),where=den>0))
        axes[0].errorbar(centers,100*p[3:-1],yerr=100*err[3:-1],color=c,ls=ls,marker='.',label=m)
        if a.sum(): axes[1].stairs(100*num[3:-1]/a.sum(),e,color=c,linestyle=ls,label=m)
    axes[0].set(ylabel='P(post topology | pre topology, muon bin) [%]',ylim=(0,100)); axes[1].set(ylabel='Migrated fraction of all CC events / bin [%]')
    for ax in axes: ax.set(xlabel=f'{label} [{units}]'); ax.legend(fontsize=8)
    fig.suptitle(f'{flavour} CC | {threshold} | {transition} | binomial MC errors')
    save(fig,Path(outdir)/flavour/'CC'/threshold/'muon'/name/transition,formats)


def render(results,config,outdir,thresholds=None,cohorts=('all',),variables=DEFAULT_VARIABLES,
           reference='hA2018',formats=('pdf','png'),include_muon=True,matrix_norms=('row','count'),matrices_only=False,muon_norms=('cc','shape')):
    thresholds=list(thresholds or config['thresholds']); variables=list(variables)
    if not set(matrix_norms)<= {'row','count'}: raise ValueError('unknown matrix normalization')
    if not set(thresholds)<=set(config['thresholds']): raise ValueError('requested thresholds absent from cache')
    if not set(cohorts)<=set(COHORTS) or not set(variables)<=set(HAD_VARS): raise ValueError('unknown cohort or hadronic variable')
    for f in config['flavours']:
        for th in thresholds:
            print(f'Plotting {f} CC {th}',flush=True)
            for cohort in cohorts:
                for name in variables:
                    for norm in matrix_norms:
                        matrix_panel(results,f,th,cohort,name,outdir=outdir,formats=formats,norm=norm)
                    if 'row' in matrix_norms and reference in models_for(results,f): matrix_panel(results,f,th,cohort,name,reference=reference,outdir=outdir,formats=formats)
                    if not matrices_only:
                        marginals(results,f,th,cohort,name,outdir,formats)
                        shifts(results,f,th,cohort,name,outdir,formats)
            if include_muon:
                for name in MU_VARS:
                    for s in MU_SELECTIONS:
                        for norm in muon_norms: muon_spectra(results,f,th,name,s,outdir,formats,norm=norm)
                    for t in TRANSITIONS: muon_transition(results,f,th,name,t,outdir,formats)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',required=True); p.add_argument('--out'); p.add_argument('--thresholds',nargs='+'); p.add_argument('--cohorts',nargs='+',choices=COHORTS,default=['all']); p.add_argument('--variables',nargs='+',choices=HAD_VARS,default=list(DEFAULT_VARIABLES)); p.add_argument('--all-variables',action='store_true'); p.add_argument('--formats',nargs='+',choices=['pdf','png'],default=['pdf','png']); p.add_argument('--no-muon',action='store_true'); p.add_argument('--reference',default='hA2018',choices=list(MODELS)); p.add_argument('--matrix-norms',nargs='+',choices=['row','count'],default=['row','count']); p.add_argument('--matrices-only',action='store_true',help='Skip hadron marginals and shifts; use --no-muon to skip muon plots too'); p.add_argument('--muon-only',action='store_true',help='Plot only muon spectra and topology transitions'); p.add_argument('--muon-norms',nargs='+',choices=['cc','shape'],default=['cc','shape']); a=p.parse_args()
    if a.muon_only and a.no_muon: p.error('--muon-only conflicts with --no-muon')
    plt.switch_backend('Agg'); r,c=load_results(a.run_dir); render(r,c,a.out or str(Path(a.run_dir)/'plots'),a.thresholds,a.cohorts,() if a.muon_only else (HAD_VARS if a.all_variables else a.variables),a.reference,a.formats,not a.no_muon,a.matrix_norms,a.matrices_only,a.muon_norms)
if __name__=='__main__': main()
