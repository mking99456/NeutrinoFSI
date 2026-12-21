import argparse
from neutrino_topology import BASE,MODELS,FLAVOURS,run
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',default=str(BASE)); p.add_argument('--source',choices=['gst','flat'],default='gst')
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    p.add_argument('--flavours',nargs='+',choices=list(FLAVOURS),default=['numu'])
    p.add_argument('--max-files',type=int,default=1); p.add_argument('--all-files',action='store_true')
    p.add_argument('--out',default='neutrino_outputs/validation'); p.add_argument('--step-size',default='50 MB'); p.add_argument('--force',action='store_true')
    p.add_argument('--common-jobs',action='store_true',help='Use only common expected numu GST job IDs across selected models')
    a=p.parse_args(); run(a.base,a.source,a.models,a.flavours,None if a.all_files else a.max_files,a.out,a.step_size,a.force,common_jobs=a.common_jobs)
