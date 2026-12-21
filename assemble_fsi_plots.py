#!/usr/bin/env python3
"""Assemble one bookmarked PDF per channel, based on the latest plot manifest."""
import argparse,json
from pathlib import Path
from pypdf import PdfReader,PdfWriter

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plots',default='plots/fsi_v1');p.add_argument('--out',default='documents/fsi_v1');p.add_argument('--channel',nargs='+');args=p.parse_args()
    root=Path(args.plots);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    records=json.loads((root/'plot_manifest.json').read_text())
    channels=list(dict.fromkeys(r['channel'] for r in records))
    if args.channel:channels=[c for c in channels if c in args.channel]
    if not channels:raise ValueError('No matching plots')
    for c in channels:
        w=PdfWriter(); groups={}; obs_groups={};energy_groups={}
        rr=[r for r in records if r['channel']==c]
        for r in rr:
            path=root/r['path'];pdf=PdfReader(path)
            if len(pdf.pages)!=1:raise ValueError(f'Expected one page: {path}')
            idx=len(w.pages);w.add_page(pdf.pages[0]);kind=r['kind'];obs=r['observable'];e=r['energy'];t=r['threshold']
            if kind not in groups:groups[kind]=w.add_outline_item(kind.replace('_',' '),idx)
            k=(kind,obs)
            if k not in obs_groups:obs_groups[k]=w.add_outline_item(obs or kind,idx,parent=groups[kind])
            ke=(*k,e)
            if ke not in energy_groups:energy_groups[ke]=w.add_outline_item(f'{e} MeV' if e else 'Overview',idx,parent=obs_groups[k])
            w.add_outline_item(f'{t} MeV threshold' if e else path.stem,idx,parent=energy_groups[ke])
        dest=out/f'{c}.pdf';tmp=dest.with_suffix('.tmp.pdf')
        with tmp.open('wb') as f:w.write(f)
        if len(PdfReader(tmp).pages)!=len(rr):raise ValueError('Page count mismatch')
        tmp.replace(dest);print(f'{dest}: {len(rr)} pages')
if __name__=='__main__':main()
