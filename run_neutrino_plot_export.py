#!/usr/bin/env python3
"""Resumable, process-isolated notebook 10 and migration-breakdown plot export.
Place beside the latest neutrino_kinematics_plots.py and v2 topology modules.
Reads only aggregated NPZ caches. python run_neutrino_plot_export.py --help
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

os.environ['MPLBACKEND'] = 'Agg'
# Avoid accidental BLAS thread oversubscription on a shared GPVM.
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_env, '1')


def modules():
    import neutrino_kinematics as kin
    import neutrino_kinematics_plots as plots
    from neutrino_topology import LABELS
    return kin, plots, LABELS


def complete(path):
    """Cheap structural check, not a full PDF/PNG decoder."""
    try:
        with path.open('rb') as f:
            start = f.read(8)
            if path.suffix == '.pdf':
                if not start.startswith(b'%PDF-'): return False
                f.seek(max(0, path.stat().st_size - 2048))
                return f.read().rstrip().endswith(b'%%EOF')
            if path.suffix == '.png':
                if start != b'\x89PNG\r\n\x1a\n' or path.stat().st_size < 32: return False
                f.seek(-12, 2)
                return f.read() == b'\x00\x00\x00\x00IEND\xaeB`\x82'
    except OSError:
        return False
    return False


def pending(stem, formats, overwrite=False, repair=False):
    todo = []
    for ext in formats:
        p = stem.with_suffix('.' + ext)
        if not p.exists() or overwrite or (repair and not complete(p)):
            todo.append(ext)
        elif not complete(p):
            raise RuntimeError(f'Existing file looks incomplete: {p}. Use --repair-invalid to replace only invalid outputs.')
    return todo


def atomic_save(fig, stem, formats, opts):
    """Never expose partial output. Existing valid files are not replaced by default."""
    import matplotlib.pyplot as plt
    stem = Path(stem)
    try:
        for ext in pending(stem, formats, opts['overwrite'], opts['repair_invalid']):
            dest = stem.with_suffix('.' + ext)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmpname = tempfile.mkstemp(prefix='.plot-', suffix='.' + ext, dir=dest.parent)
            os.close(fd)
            tmp = Path(tmpname)
            try:
                fig.savefig(tmp, format=ext, dpi=150, bbox_inches='tight')
                if not complete(tmp): raise RuntimeError(f'Rendered file failed structural check: {dest}')
                # A complete, newly rendered file is published atomically. Link prevents
                # clobbering if another process creates an absent destination meanwhile.
                if opts['overwrite'] or (opts['repair_invalid'] and dest.exists() and not complete(dest)):
                    os.replace(tmp, dest)
                else:
                    try: os.link(tmp, dest)
                    except FileExistsError:
                        if not complete(dest): raise RuntimeError(f'Concurrent incomplete output: {dest}')
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        plt.close(fig)
        fig.clear()


def make_jobs(cfg, a, kin, plots):
    """Each task represents one figure, with precisely the old Section 7 path."""
    ths = a.thresholds or cfg['thresholds']
    fs = a.flavours or cfg['flavours']
    models = a.breakdown_models or cfg['models']
    variables = a.variables or list(kin.HAD_VARS)
    for requested, allowed, desc in ((ths,cfg['thresholds'],'threshold'),(fs,cfg['flavours'],'flavour'),
                                     (models,cfg['models'],'model'),(variables,kin.HAD_VARS,'hadronic variable'),
                                     (a.cohorts,kin.COHORTS,'cohort')):
        if not set(requested) <= set(allowed): raise ValueError(f'Unknown or unavailable {desc}: {set(requested)-set(allowed)}')
    if 'standard' in a.sections and a.reference not in cfg['models']:
        raise ValueError('Reference model absent: use --reference with a model in the production')
    jobs = []
    def add(kind, stem, **kwargs):
        jobs.append(dict(kind=kind,stem=str(stem),**kwargs))
    for f in fs:
        for th in ths:
            base = Path(f)/'CC'/th
            for c in a.cohorts:
                for v in variables:
                    args=dict(flavour=f,threshold=th,cohort=c,name=v)
                    if 'standard' in a.sections:
                        for n in ('count','row'):
                            add('matrix',base/c/v/n,**args,norm=n)
                        if len(cfg['models']) > 1:
                            add('matrix',base/c/v/('row_minus_'+a.reference),**args,norm='row',reference=a.reference)
                        add('marginals',base/c/v/'marginals',**args)
                        add('shifts',base/c/v/'shifts',**args)
                    if 'kinematic' in a.sections:
                        for m in models:
                            for n in a.breakdown_norms:
                                p=base/c/v/m
                                add('kinematic',p/f'origin_destination_{n}_g{a.groups}',**args,model=m,norm=n)
                                if a.gain_loss:
                                    add('gain_loss',p/f'gain_loss_{n}',**args,model=m,norm=n)
            for v in kin.MU_VARS:
                args=dict(flavour=f,threshold=th,name=v)
                for s in plots.MU_SELECTIONS:
                    if 'standard' in a.sections:
                        for n in ('cc','shape'):
                            suffix='_spectra' if n=='cc' else '_spectra_shape'
                            add('muon_spectra',base/'muon'/v/(s+suffix),**args,selection=s,norm=n)
                    if 'muon' in a.sections:
                        for m in models:
                            # Count, shape and conditional probability in one figure.
                            add('muon',base/'muon'/v/m/(s+'_origin_destination'),**args,model=m,selection=s)
                            if a.retained_lost_gained:
                                add('retained',base/'muon'/v/m/(s+'_retained_lost_gained'),**args,model=m,selection=s)
                if 'standard' in a.sections:
                    for t in plots.TRANSITIONS:
                        add('muon_transition',base/'muon'/v/t,**args,transition=t)
            if 'topology' in a.sections:
                for m in models:
                    add('topology',base/'topology'/'combined'/m/'origin_destination',flavour=f,threshold=th,model=m)
    for j in jobs:
        standard=j['kind'] in ('matrix','marginals','shifts','muon_spectra','muon_transition')
        j['stem']=str((a.out if standard else a.breakdown_out)/j['stem'])
    return jobs


def groups_for(edges, n_groups):
    """Partition exact existing bins into contiguous, nearly equal-size groups."""
    import numpy as np
    nb=len(edges)-1
    parts=np.array_split(np.arange(nb),min(n_groups,nb))
    groups=[[0],[1],[2]] + [(p+3).tolist() for p in parts] + [[nb+3]]
    labels=['No proton','Undefined','Underflow'] + [
        f'{edges[p[0]]:.4g} to {edges[p[-1]+1]:.4g}' for p in parts] + ['Overflow']
    import matplotlib.pyplot as plt
    colors=['#777777','#b49bbd','#d2c9ac'] + [plt.get_cmap('viridis')(x) for x in np.linspace(.12,.88,len(parts))] + ['#ad6c48']
    return groups,labels,colors


def partition(m, groups):
    import numpy as np
    # Rows are horizontal-axis bins, columns are colored components.
    assert sorted(i for g in groups for i in g)==list(range(m.shape[0]))
    pre=np.stack([m[:,g].sum(axis=1) for g in groups],axis=1)
    post=np.stack([m[g,:].sum(axis=0) for g in groups],axis=1)
    if not np.array_equal(pre.sum(axis=1),m.sum(axis=1)) or not np.array_equal(post.sum(axis=1),m.sum(axis=0)):
        raise ValueError('Grouped migration does not close')
    return pre,post


def shift_partition(m):
    """Approximate signed shift from histogram index difference, not exact event Δx."""
    import numpy as np
    n=m.shape[0]; i,j=np.indices(m.shape); valid_i=(i>=3)&(i<n-1); valid_j=(j>=3)&(j<n-1)
    d=j-i; both=valid_i&valid_j
    def side(other, other_valid, own_valid, axis):
        masks=[other==0,other==1,other==2,other==n-1,other_valid&~own_valid,
               both&(d<=-3),both&(d>=-2)&(d<=-1),both&(d==0),both&(d>=1)&(d<=2),both&(d>=3)]
        assert np.all(np.sum(masks,axis=0)==1)
        return np.stack([np.where(mask,m,0).sum(axis=axis) for mask in masks],axis=1)
    pre=side(j,valid_j,valid_i,1); post=side(i,valid_i,valid_j,0)
    assert np.array_equal(pre.sum(1),m.sum(1)) and np.array_equal(post.sum(1),m.sum(0))
    return pre,post,['Other: no proton','Other: undefined','Other: underflow','Other: overflow','Other: in range (own special)',
                     'Decrease ≥3 bins','Decrease 1–2 bins','Same bin','Increase 1–2 bins','Increase ≥3 bins'],\
           ['#777777','#b49bbd','#d2c9ac','#ad6c48','#5e926b','#20599a','#8cb9e4','#b8b8b8','#efb27c','#bc5143']


def scale(values, mode, visible, total):
    import numpy as np
    x=np.asarray(values,float).copy()
    if mode=='count': return x
    if mode=='conditional':
        den=x.sum(axis=1,keepdims=True)
        return np.divide(100*x,den,out=np.zeros_like(x),where=den>0)
    if mode=='shape':
        den=x[visible].sum()
        x[~visible]=0
    elif mode in ('cohort','cc'): den=total
    else: raise ValueError(mode)
    return x*(100/den) if den else np.zeros_like(x)


Y_LABEL={'count':'Events / bin','conditional':'Conditional probability [%]','shape':'In-range selected events / bin [%]',
         'cohort':'All cohort events / bin [%]','cc':'All CC events / bin [%]'}


def stack(ax, values, xedges, colors, mode, visible, total, discrete=False):
    import numpy as np
    a=scale(values,mode,visible,total); bottom=np.zeros(len(a))
    for k,color in enumerate(colors):
        y=a[:,k]
        if discrete:
            ax.bar((xedges[:-1]+xedges[1:])/2,y,width=np.diff(xedges)*.87,bottom=bottom,color=color,linewidth=0)
        else:
            ax.stairs(bottom+y,xedges,baseline=bottom,fill=True,color=color,linewidth=.2)
        bottom+=y
    ax.set_ylabel(Y_LABEL[mode]); ax.set_xlim(xedges[0],xedges[-1]); ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    if mode=='conditional': ax.set_ylim(0,100)
    if mode=='count': ax.ticklabel_format(axis='y',style='sci',scilimits=(0,4))
    if mode=='shape' and not values[visible].sum(): ax.text(.5,.5,'No in-range events',transform=ax.transAxes,ha='center')
    if mode=='conditional' and not values.sum(): ax.text(.5,.5,'No events',transform=ax.transAxes,ha='center')


def paired_figure(pre,post,labels,colors,xedges,visible,modes,total,title,xlabel,xticks=None,special=False,discrete=False,stage_notes=None):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(len(modes),2,figsize=(14,3.65*len(modes)+1.8),squeeze=False,sharey='row')
    for i,mode in enumerate(modes):
        for j,v in enumerate((pre,post)):
            ax=axes[i,j]; stack(ax,v,xedges,colors,mode,visible,total,discrete)
            if i==0:
                ax.set_title(('Pre-FSI — colored by destination' if j==0 else 'Post-FSI — colored by origin') +
                             ('\n'+stage_notes[j] if stage_notes else ''),fontsize=11)
            if mode=='conditional':
                ax.set_title('Destination probability given initial bin' if j==0 else 'Origin probability given final bin',fontsize=10)
            if xticks:
                ax.set_xticks(xticks[0],xticks[1],rotation=45,ha='right',fontsize=8)
            if special:
                ax.axvline(2.5,color='0.45',lw=.8); ax.axvline(len(v)-1.5,color='0.45',lw=.8)
            if i==len(modes)-1: ax.set_xlabel(xlabel)
    fig.suptitle(title,fontsize=14,y=.985)
    handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=min(5,len(labels)),fontsize=9,frameon=False,
               title='Opposite-stage category (same colors in both columns)')
    fig.subplots_adjust(left=.085,right=.98,bottom=.19 if len(modes)==2 else .15,top=.86 if stage_notes else .9,hspace=.62,wspace=.22)
    return fig


def kinematic_figure(j,data,kin,opts):
    import numpy as np
    label,unit,e=kin.VARIABLES[j['name']]; m=data[f"{j['threshold']}/{j['cohort']}/{j['name']}/matrix"]
    n=len(e)-1; assert m.shape==(n+4,n+4)
    if j['kind']=='gain_loss': pre,post,labs,colors=shift_partition(m)
    else:
        g,labs,colors=groups_for(e,opts['groups']); pre,post=partition(m,g)
    centers=(e[:-1]+e[1:])/2; ids=np.unique(np.linspace(0,n-1,7).round().astype(int))
    ticks=([0,1,2,*list(ids+3),n+3],['No p','Undef.','Under',*[f'{centers[k]:.3g}' for k in ids],'Over'])
    visible=np.zeros(n+4,bool); visible[3:-1]=True
    total=int(m.sum()); notes=[]
    for v in (pre,post):
        a=v.sum(axis=1); pct=lambda x: 100*x/total if total else 0
        notes.append(f'In range {pct(a[3:-1].sum()):.1f}% | no p {pct(a[0]):.1f}% | undef {pct(a[1]):.1f}% | tails {pct(a[2]+a[-1]):.1f}%')
    title=f"{j['model']} | {j['flavour']} CC | {j['threshold']} | {j['cohort']} | {label}\nN = {total:,} | "+('Signed bin-index shifts (not exact event Δx)' if j['kind']=='gain_loss' else 'Migration-resolved marginal spectra; original binning retained')
    fig=paired_figure(pre,post,labs,colors,np.arange(n+5)-.5,visible,[j['norm'],'conditional'],total,title,
                      f'{label} [{unit}] (bin centers; special bins categorical)',ticks,True,stage_notes=notes)
    if j['kind']=='gain_loss': fig.legends[0].set_title('Post minus pre bin shift, or opposite-stage special category')
    return fig


TOPO_COLORS=['#909090','#4477aa','#66ccee','#228833','#a6dba0','#ccbb44','#ee6677','#aa3377','#8064a2']


def muon_components(a, ids):
    import numpy as np
    pre=a[ids,:,:].sum(axis=0).T; post=a[:,ids,:].sum(axis=1).T
    assert pre.sum()==a[ids,:,:].sum() and post.sum()==a[:,ids,:].sum()
    return pre,post


def muon_figure(j,data,kin,plots,labels):
    import numpy as np
    a=data[f"{j['threshold']}/muon/{j['name']}"]; ids=plots.MU_SELECTIONS[j['selection']]
    label,unit,e=kin.VARIABLES[j['name']]; total=int(a.sum()); pre,post=muon_components(a,ids)
    notes=[]
    for v in (pre,post):
        sel=v.sum(); inside=v[3:-1].sum(); notes.append(f'N selected = {sel:,} ({100*sel/total if total else 0:.2f}% CC); outside range {100*(sel-inside)/sel if sel else 0:.2f}%')
    if j['kind']=='retained':
        import matplotlib.pyplot as plt
        other=[i for i in range(a.shape[0]) if i not in ids]
        keep=a[ids,:,:][:,ids,:].sum(axis=(0,1)); lost=a[ids,:,:][:,other,:].sum(axis=(0,1)); gain=a[other,:,:][:,ids,:].sum(axis=(0,1))
        assert np.array_equal(keep+lost,pre.sum(1)) and np.array_equal(keep+gain,post.sum(1))
        fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained')
        for ax,shape in zip(axes,(False,True)):
            for v,l,c in zip((keep,lost,gain),('Retained','Lost','Gained'),('#228833','#cc8844','#4477aa')):
                v=v[3:-1]; den=v.sum(); ax.stairs(100*v/den if shape and den else v,e,label=f'{l} (in-range N={den:,})',color=c)
            ax.set(xlabel=f'{label} [{unit}]',ylabel='Component shape [%/bin]' if shape else 'Events / bin'); ax.legend()
        fig.suptitle(f"{j['model']} | {j['flavour']} CC | {j['threshold']} | {j['selection']} | {label}\nRetained/lost/gained; shape panel independently normalizes the three components")
        return fig
    pre=pre[3:-1]; post=post[3:-1]; vis=np.ones(len(e)-1,bool)
    title=f"{j['model']} | {j['flavour']} CC | {j['threshold']} | {j['selection']} | {label}\nPrimary muon unchanged; hadronic selection migrates"
    fig=paired_figure(pre,post,labels['combined'],TOPO_COLORS,e,vis,['count','shape','conditional'],total,title,f'{label} [{unit}]',stage_notes=notes)
    # The conditional panels condition on selected topology AND momentum bin.
    fig.axes[4].set_title('Final topology | initial selection, muon bin',fontsize=10)
    fig.axes[5].set_title('Initial topology | final selection, muon bin',fontsize=10)
    return fig


def topology_figure(j,data,labels):
    import numpy as np
    m=data[f"{j['threshold']}/topology"]; n=m.shape[0]; assert m.shape==(9,9)
    labs=labels['combined']; pre,post=partition(m,[[i] for i in range(n)])
    return paired_figure(pre,post,labs,TOPO_COLORS,np.arange(n+1)-.5,np.ones(n,bool),['count','conditional'],m.sum(),
                         f"{j['model']} | {j['flavour']} CC | {j['threshold']} | Combined topology | N={m.sum():,}",
                         'Proton–pion topology',(list(range(n)),labs),discrete=True)


def work(payload):
    import matplotlib.pyplot as plt
    kin,plots,labels=modules(); opts=payload['opts']
    results,cfg=kin.load_results(opts['run_dir'])
    # Override only this subprocess's save function, not the on-disk plotting module.
    plots.save=lambda fig,path,formats=('pdf','png'): atomic_save(fig,path,formats,opts)
    for j in payload['jobs']:
        stem=Path(j['stem']); fmts=pending(stem,opts['formats'],opts['overwrite'],opts['repair_invalid'])
        if not fmts: continue
        kind=j['kind']; start=time.monotonic()
        try:
            if kind in ('matrix','marginals','shifts','muon_spectra','muon_transition'):
                func=plots.matrix_panel if kind=='matrix' else getattr(plots,kind)
                kwargs={k:v for k,v in j.items() if k not in ('kind','stem')}
                func(results,**kwargs,outdir=opts['out'],formats=tuple(fmts))
            else:
                d=results[j['model'],j['flavour']]
                if kind in ('kinematic','gain_loss'): fig=kinematic_figure(j,d,kin,opts)
                elif kind in ('muon','retained'): fig=muon_figure(j,d,kin,plots,labels)
                elif kind=='topology': fig=topology_figure(j,d,labels)
                else: raise ValueError(kind)
                atomic_save(fig,stem,fmts,opts)
                del fig
            if not all(complete(stem.with_suffix('.'+ext)) for ext in fmts): raise RuntimeError(f'Expected output missing: {stem}')
        finally:
            plt.close('all'); gc.collect()
        print(f'  saved {stem} ({time.monotonic()-start:.1f}s)',flush=True)
    # On Linux ru_maxrss is KiB. Process exits after this batch.
    print(f'  batch peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB',flush=True)


def main():
    if len(sys.argv)==2 and sys.argv[1]=='--worker':
        work(json.load(sys.stdin)); return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=Path('neutrino_outputs/kinematics_full'))
    p.add_argument('--out',type=Path,help='Existing Section 7 output root (default RUN_DIR/plots)')
    p.add_argument('--breakdown-out',type=Path,help='New plots root (default RUN_DIR/plots_breakdowns)')
    p.add_argument('--sections',nargs='+',choices=['standard','kinematic','muon','topology'],default=['standard','kinematic','muon','topology'])
    p.add_argument('--thresholds',nargs='+'); p.add_argument('--flavours',nargs='+'); p.add_argument('--variables',nargs='+',help='Hadronic variables; default all 45')
    p.add_argument('--cohorts',nargs='+',default=['all','pre0pi','post0pi','stable1p0pi'])
    p.add_argument('--breakdown-models',nargs='+',help='Only restrict per-model breakdowns; Section 7 still compares all models')
    p.add_argument('--reference',default='hA2018')
    p.add_argument('--formats',nargs='+',choices=['pdf','png'],default=['pdf'])
    p.add_argument('--breakdown-norms',nargs='+',choices=['count','cohort','shape'],default=['count'],help='Hadronic top panels; bottom always conditional')
    p.add_argument('--groups',type=int,default=6,help='Number of opposite-stage physical color groups')
    p.add_argument('--gain-loss',action='store_true',help='Additional approximate bin-shift decomposition')
    p.add_argument('--retained-lost-gained',action='store_true',help='Additional muon spectra')
    p.add_argument('--batch-size',type=int,default=20,help='Maximum figures in each fresh sequential process')
    p.add_argument('--max-figures',type=int,help='Stop after this many missing figures (useful benchmark)')
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--overwrite',action='store_true'); p.add_argument('--repair-invalid',action='store_true')
    a=p.parse_args()
    if a.batch_size<1 or a.groups<1 or (a.max_figures is not None and a.max_figures<1): p.error('batch size, groups and max figures must be positive')
    # Stable de-duplication of user lists to prevent duplicate tasks.
    for key in ('sections','thresholds','flavours','variables','cohorts','breakdown_models','formats','breakdown_norms'):
        v=getattr(a,key)
        if v is not None: setattr(a,key,list(dict.fromkeys(v)))
    a.run_dir=a.run_dir.resolve(); a.out=(a.out or a.run_dir/'plots').resolve(); a.breakdown_out=(a.breakdown_out or a.run_dir/'plots_breakdowns').resolve()
    cfg=json.loads((a.run_dir/'kin_selection.json').read_text()); manifest=json.loads((a.run_dir/'kin_manifest.json').read_text())
    if manifest['status']!='complete': raise ValueError('Kinematic production is incomplete')
    kin,plots,_=modules()
    import inspect
    if 'norm' not in inspect.signature(plots.muon_spectra).parameters or 'norm' not in inspect.signature(plots.matrix_panel).parameters:
        raise RuntimeError('Install the latest neutrino_kinematics_plots.py with count and shape support')
    jobs=make_jobs(cfg,a,kin,plots); todo=[]; files_missing=0; counts={}
    for j in jobs:
        fmts=pending(Path(j['stem']),a.formats,a.overwrite,a.repair_invalid)
        if fmts:
            todo.append(j); files_missing+=len(fmts); counts[j['kind']]=counts.get(j['kind'],0)+1
    print(f'Planned {len(jobs):,} figures; {len(jobs)-len(todo):,} already complete; {len(todo):,} to render ({files_missing:,} output files).',flush=True)
    print('Remaining by plot type:',json.dumps(counts,sort_keys=True),flush=True)
    if a.max_figures: todo=todo[:a.max_figures]; print(f'Limited to {len(todo)} figures this invocation.',flush=True)
    if a.dry_run or not todo: return
    opts={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    t=time.monotonic(); n=len(todo)
    for i in range(0,n,a.batch_size):
        batch=todo[i:i+a.batch_size]
        print(f'Batch {i//a.batch_size+1} | {i}/{n} figures done | elapsed {(time.monotonic()-t)/60:.1f} min',flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],input=json.dumps({'opts':opts,'jobs':batch}),text=True,check=True)
        done=i+len(batch); elapsed=time.monotonic()-t
        print(f'Progress {done}/{n} | elapsed {elapsed/60:.1f} min | estimated remaining {elapsed*(n-done)/done/60:.1f} min',flush=True)
    print(f'Finished {n} figures in {(time.monotonic()-t)/60:.1f} minutes.',flush=True)

if __name__=='__main__': main()
