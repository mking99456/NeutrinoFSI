#!/usr/bin/env python3
"""Cached phase-1 summaries and optional PDF/CSV export; never reads event trees."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import fsi_definitions as fd
from fsi_validation import load_reports, load_source


def source_fate_table(source='production',rerun_source='production_rerun_10M',allow_partial=False):
    """Exact stored fate counts from legacy NPZ metadata (no ROOT or stat of ROOT paths)."""
    rows=[]; missing=[]
    for m in fd.ACTIVE_MODELS:
        for e in fd.ENERGIES:
            try:
                meta=load_source(m,e,source,rerun_source,allow_partial)
            except FileNotFoundError as exc:
                missing.append((m,e,str(exc))); continue
            for k,v in meta['fate_counts'].items():
                rows.append(dict(model=m,energy=e,fate=int(k),label=fd.fate_label(int(k)),
                    count=int(v),generated=meta['n_generated'],fraction=int(v)/meta['n_generated']))
    return pd.DataFrame(rows),missing


def report_tables(reports):
    tables={k:[] for k in ('samples','joint','diagnostics','schema_coverage','particle_quality',
                           'pdg_by_fate','single_plus_breakup','dist_joint','photons_joint','examples',
                           'pion_multiplicity','fate_sample_vs_full','schemas','ranges')}
    for (m,e),r in reports.items():
        n=r['n_scanned']; base=dict(model=m,energy=e)
        tables['samples'].append(dict(**base,scanned=n,generated=r['n_generated'],
            full_scan=r['full_scan'],schemas=len(r['schema']),files=len({x['file'] for x in r['ranges']}),
            nominal_mismatch=r['diagnostics'].get('nominal_fate_channel_mismatch',0)))
        for key,c in r['joint'].items():
            f,ch=map(int,key.split(',')); nf=r['fate_counts'][str(f)]
            tables['joint'].append(dict(**base,fate=f,fate_label=fd.fate_label(f),channel=fd.CHANNEL_NAMES[ch],
                count=c,fraction_of_fate=c/nf,fraction_of_scanned=c/n))
        for name,c in r['diagnostics'].items():
            den=r['diagnostic_denominators'][name]
            tables['diagnostics'].append(dict(**base,diagnostic=name,count=c,eligible=den,
                                              fraction=c/den if den else np.nan))
        from fsi_validation import OPTIONAL
        for branch in OPTIONAL:
            c=r['branch_coverage'].get(branch,0)
            tables['schema_coverage'].append(dict(**base,branch=branch,events=c,fraction=c/n))
        for species,q in r['particle_quality'].items():
            tables['particle_quality'].append(dict(**base,species=species,**q))
        for key,c in r['pdg_by_fate'].items():
            f,p=map(int,key.split(',')); tables['pdg_by_fate'].append(dict(**base,fate=f,pdg=p,count=c))
        for key,c in r['single_plus_breakup'].items():
            f,b,h=map(int,key.split(',')); tables['single_plus_breakup'].append(dict(**base,fate=f,
                emitted_p_n_or_light_ion=bool(b),recorded_heavy_ion=bool(h),count=c))
        for key,c in r['dist_joint'].items():
            f,ch,status=map(int,key.split(',')); tables['dist_joint'].append(dict(**base,fate=f,
                channel=fd.CHANNEL_NAMES[ch],dist_status=('negative','nonnegative','nonfinite','missing')[status],count=c))
        for key,c in r['photons_joint'].items():
            f,ch,ng=map(int,key.split(',')); tables['photons_joint'].append(dict(**base,fate=f,
                channel=fd.CHANNEL_NAMES[ch],photons=str(ng) if ng<4 else '4+',count=c))
        for key,c in r['pion_multiplicity'].items():
            p,z,mi=map(int,key.split(',')); tables['pion_multiplicity'].append(dict(**base,npip=p,npi0=z,npim=mi,count=c))
        for k in sorted(set(r['fate_counts'])|set(r['full_fate_counts']),key=int):
            cs=r['fate_counts'].get(k,0); cf=r['full_fate_counts'].get(k,0)
            tables['fate_sample_vs_full'].append(dict(**base,fate=int(k),sample_count=cs,full_count=cf,
                sample_fraction=cs/n,full_fraction=cf/r['n_generated'],
                difference_pp=100*(cs/n-cf/r['n_generated'])))
        for name,examples in r['examples'].items():
            for ex in examples: tables['examples'].append(dict(**base,diagnostic=name,**ex))
        for schema in r['schema']: tables['schemas'].append(dict(**base,**schema))
        for ran in r['ranges']: tables['ranges'].append(dict(**base,**ran))
    return {k:pd.DataFrame(v) for k,v in tables.items()}


def joint_matrix(report, codes=None, normalization='row'):
    """Missing fate rows are NaN in row-normalized mode, not fake zero fractions."""
    codes=list(codes) if codes is not None else sorted(set(fd.FATE_NAMES)|{int(k) for k in report['fate_counts']})
    mat=np.array([[report['joint'].get(f'{f},{c}',0) for c in range(len(fd.CHANNEL_NAMES))] for f in codes],dtype=np.int64)
    if normalization=='counts': return mat
    if normalization=='generated': return 100.*mat/report['n_scanned']
    if normalization!='row': raise ValueError(normalization)
    den=mat.sum(axis=1,keepdims=True)
    return np.divide(100.*mat,den,out=np.full(mat.shape,np.nan),where=den>0)


def plot_joint(reports,energy,normalization='row'):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LogNorm
    available=[m for m in fd.ACTIVE_MODELS if (m,energy) in reports]
    if not available: return None
    codes=sorted(set(fd.FATE_NAMES)|{int(k) for m in available for k in reports[m,energy]['fate_counts']})
    mats=[joint_matrix(reports[m,energy],codes,normalization) for m in available]
    fig,axs=plt.subplots(2,3,figsize=(17,8.8),layout='constrained',squeeze=False)
    cmap=plt.get_cmap('viridis').copy(); cmap.set_bad('0.85')
    # Common scale across all six panels. Count mode uses log to reveal rare channels.
    if normalization=='counts':
        norm=LogNorm(vmin=1,vmax=max(1.01,max(float(x.max()) for x in mats)))
        mats=[np.ma.masked_less_equal(x,0) for x in mats]
    else: norm=Normalize(0,100)
    for ax,m,mat in zip(axs.flat,available,mats):
        im=ax.imshow(mat,aspect='auto',cmap=cmap,norm=norm)
        ax.set(xticks=range(len(fd.CHANNEL_LABELS)),xticklabels=fd.CHANNEL_LABELS,
               yticks=range(len(codes)),yticklabels=[fd.fate_label(f) for f in codes],
               title=f"{m} (N={reports[m,energy]['n_scanned']:,})")
        for i in range(len(codes)):
            for j in range(len(fd.CHANNEL_NAMES)):
                v=mat[i,j]
                if np.ma.is_masked(v) or not np.isfinite(v): continue
                text=f'{int(v):,}' if normalization=='counts' else f'{v:.2f}' if 0<v<1 else f'{v:.1f}'
                ax.text(j,i,text,ha='center',va='center',fontsize=7,color='black' if norm(v)>.64 else 'white')
    for ax in list(axs.flat)[len(available):]: ax.set_visible(False)
    fig.colorbar(im,ax=list(axs.flat)[:len(available)],label={'row':'Fraction of reported fate [%]',
                    'generated':'Fraction of scanned events [%]','counts':'Scanned events (log color scale)'}[normalization])
    fig.suptitle(f'{energy} MeV | Stored ginuke fate vs recorded pion content')
    return fig


def plot_fate_energy(table):
    import matplotlib.pyplot as plt
    if table.empty: return None
    codes=sorted(set(fd.FATE_NAMES)|set(table.fate))
    fig,axs=plt.subplots((len(codes)+2)//3,3,figsize=(13,3.2*((len(codes)+2)//3)),sharex=True,squeeze=False)
    for ax,code in zip(axs.flat,codes):
        for m in fd.ACTIVE_MODELS:
            subset=table[table.model==m]
            if subset.empty: continue
            available=sorted(subset.energy.unique())
            f=subset[subset.fate==code].set_index('energy').fraction.reindex(available,fill_value=0)
            color,ls=fd.STYLES[m]; ax.plot(available,f*100,color=color,ls=ls,marker='o',label=m,ms=4)
        ax.set(title=fd.fate_label(code),xticks=fd.ENERGIES,ylabel='Generated events [%]',ylim=(0,None)); ax.grid(alpha=.2)
    for ax in list(axs.flat)[len(codes):]: ax.set_visible(False)
    handles,labels=axs.flat[0].get_legend_handles_labels()
    if handles: fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3)
    fig.supxlabel('Incident pion KE [MeV]'); fig.suptitle('Stored fate fractions | full legacy metadata',y=.99)
    fig.tight_layout(rect=(0,.03,1,.88))
    return fig


def export(reports,out='plots/fsi_validation_v1',full_fates=None,plots=True):
    """Write compact tables and figures, closing every figure immediately."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    tables=report_tables(reports)
    for name,table in tables.items(): table.to_csv(out/f'{name}.csv',index=False)
    if full_fates is None and reports:
        rows=[]
        for (m,e),r in reports.items():
            rows.extend(dict(model=m,energy=e,fate=int(k),count=c,generated=r['n_generated'],fraction=c/r['n_generated'])
                        for k,c in r['full_fate_counts'].items())
        full_fates=pd.DataFrame(rows)
    if full_fates is not None: full_fates.to_csv(out/'full_source_fates.csv',index=False)
    if plots:
        import matplotlib.pyplot as plt
        def save(fig,path):
            if fig is None: return
            try: fig.savefig(path,bbox_inches='tight')
            finally: plt.close(fig)
        with plt.ioff():
            if full_fates is not None: save(plot_fate_energy(full_fates),out/'full_source_fates_vs_energy.pdf')
            for e in fd.ENERGIES:
                for mode in ('row','counts','generated'):
                    save(plot_joint(reports,e,mode),out/f'KE_{e}_{mode}_fate_vs_pions.pdf')
    return tables


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='fsi_validation_v1',help='Input JSON report directory')
    ap.add_argument('--plots',default='plots/fsi_validation_v1',help='Output CSV/PDF directory')
    ap.add_argument('--max-events',type=int,default=1_000_000); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--source',default='production'); ap.add_argument('--rerun-source',default='production_rerun_10M')
    ap.add_argument('--allow-partial',action='store_true'); ap.add_argument('--tables-only',action='store_true')
    ap.add_argument('--include-source-metadata',action='store_true',help='Also read original NPZ fate counts for unscanned samples')
    args=ap.parse_args()
    if not args.tables_only:
        import matplotlib; matplotlib.use('Agg')
    reports=load_reports(args.out,args.max_events,args.seed)
    full=None
    if args.include_source_metadata:
        full,missing=source_fate_table(args.source,args.rerun_source,args.allow_partial)
        if missing: print('Missing source metadata:',missing)
    if not reports and (full is None or full.empty): raise SystemExit('No reports or source metadata found')
    export(reports,args.plots,full,not args.tables_only)
    missing=[(m,e) for m in fd.ACTIVE_MODELS for e in fd.ENERGIES if (m,e) not in reports]
    print(f'Saved {args.plots}; {len(reports)}/30 scan reports. Missing: {missing}')


if __name__=='__main__': main()
