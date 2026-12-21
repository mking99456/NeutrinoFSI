"""Schema shared by the CC1p0pi production and plotting scripts. GeV, degrees."""
import numpy as np
MODELS=dict(zip(('hA2018','hN2018','INCLv5','G4BertCasc','hA2025','hN2025'),(f'AR25_20{x}_01_002' for x in 'ijklmn')))
BASE='/exp/sbnd/data/users/kplows/genie_comparisons/sungbin'
VERSION='ccnp0pi-v2.0'
MP=.938272088; MPI=.13957039; MMU=.1056583755
MODES=('QE','MEC','RES','DIS','COH','DFR','Other','Multiple')
FLAGS=('qel','mec','res','dis','coh','dfr')
STATES=('pre_lost','pre_retained','post_retained','post_gained')
TOPO=('0p0pi','1p0pi','2p0pi','3p0pi','4+p0pi','1pi+','1pi-','1pi0','2+pi','other_veto')
# Mode of threshold, proton lower/upper, charged pion lower, muon lower/upper.
PROFILES={
 'p30_pi50':('ke',.03,None,.05,.05,None),
 'p50_pi50':('ke',.05,None,.05,.05,None),
 'p70_pi50':('ke',.07,None,.05,.05,None),
 'p50_strict0pi':('ke',.05,None,0.,.05,None),
 'sbnd_cc1p0pi':('p',.3,1.,.07,.22,1.),
}
# Keep old names for exactly 1p. Inclusive Np and Mp are overlapping selections.
MULTIPLICITIES={'':(1,1),'_2p':(2,2),'_3p':(3,3),'_4plusp':(4,None),'_Np':(1,None),'_Mp':(2,None)}
SELECTION_PROFILE={name+suffix:name for name in PROFILES for suffix in (('',) if name=='sbnd_cc1p0pi' else MULTIPLICITIES)}
SELECTION_BOUNDS={name+suffix:MULTIPLICITIES[suffix] for name in PROFILES for suffix in (('',) if name=='sbnd_cc1p0pi' else MULTIPLICITIES)}
SELECTIONS={name:PROFILES[profile] for name,profile in SELECTION_PROFILE.items()}
DEFAULT_SELECTIONS=tuple('p50_pi50'+suffix for suffix in MULTIPLICITIES)+('sbnd_cc1p0pi',)
TKI_SUFFIXES=('dpt','dalpha','dphi','dptx','dpty')
SYSTEMS={'leading':'','total':'total_','visible':'visible_','visible_all':'visible_all_'}
SYSTEM_LABELS={'leading':'Leading selected proton','total':'Sum of selected protons','visible':'Thresholded visible hadrons','visible_all':'Visible hadrons, no p/pi cuts'}
VARIABLES={
 'mu_p':(r'$p_\mu$ [GeV/c]',np.linspace(0,2,41)),
 'mu_costh':(r'$\cos\theta_\mu$',np.linspace(-1,1,41)),
 'p_p':(r'$p_p$ [GeV/c]',np.linspace(0,2,41)),
 'p_costh':(r'$\cos\theta_p$',np.linspace(-1,1,41)),
 'dpt':(r'$\delta p_T$ [GeV/c]',np.linspace(0,1.5,41)),
 'dalpha':(r'$\delta\alpha_T$ [deg]',np.linspace(0,180,37)),
 'dphi':(r'$\delta\phi_T$ [deg]',np.linspace(0,180,37)),
 'dptx':(r'$\delta p_{T,x}$ [GeV/c]',np.linspace(-1,1,41)),
 'dpty':(r'$\delta p_{T,y}$ [GeV/c]',np.linspace(-1,1,41)),
}
CORE=tuple(VARIABLES)[:7]
# Existing proton/TKI names now explicitly mean the leading selected proton.
for k in ('p_p','p_costh',*TKI_SUFFIXES):
 label,edges=VARIABLES[k]; VARIABLES[k]=(label+' (leading p)',edges)
for system,prefix in SYSTEMS.items():
 if not prefix: continue
 for k in TKI_SUFFIXES:
  label,edges=VARIABLES[k]; VARIABLES[prefix+k]=(label.replace(' (leading p)','')+' ('+system+')',edges.copy())
for rank in (2,3,4):
 VARIABLES[f'p{rank}_p']=(rf'$p_{{p,{rank}}}$ [GeV/c]',VARIABLES['p_p'][1].copy())
 VARIABLES[f'p{rank}_costh']=(rf'$\cos\theta_{{p,{rank}}}$',VARIABLES['p_costh'][1].copy())
VARIABLES['total_p']=(r'$|\sum \vec p_p|$ [GeV/c]',np.linspace(0,3,61))
VARIABLES['total_costh']=(r'$\cos\theta_{\sum p}$',VARIABLES['p_costh'][1].copy())
VARIABLES['sum_p_ke']=(r'$\sum T_p$ [GeV]',np.linspace(0,3,61))
QC={ 'hit_p':(r'$|p_n|$ [GeV/c]',np.linspace(0,1,51)), 'hit_deficit':('Neutron energy deficit [GeV]',np.linspace(-.05,.5,56)), 'hit_pl':('Neutron longitudinal momentum [GeV/c]',np.linspace(-.8,.8,65)), **{k:VARIABLES[k] for k in ('dptx','dpty','dalpha')}}
COLORS=dict(zip(MODELS,('black','tab:red','tab:blue','tab:green','black','tab:red')))
MODE_COLORS=('tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown','tab:gray','tab:pink')
def norm(v): return np.linalg.norm(v,axis=1)
def dot(a,b): return np.einsum('ij,ij->i',a,b)
def unit(v):
 n=norm(v); return np.divide(v,n[:,None],out=np.full(v.shape,np.nan),where=n[:,None]>1e-12)
def transverse(v,z): return v-dot(v,z)[:,None]*z
def angle(a,b): return np.degrees(np.arccos(np.clip(dot(unit(a),unit(b)),-1,1)))
def observables(mu,p,z):
 mt=transverse(mu,z); pt=transverse(p,z); delta=mt+pt
 return dict(mu_p=norm(mu),mu_costh=np.clip(dot(unit(mu),z),-1,1),p_p=norm(p),p_costh=np.clip(dot(unit(p),z),-1,1),dpt=norm(delta),dalpha=angle(-mt,delta),dphi=angle(-mt,pt),dptx=dot(np.cross(z,unit(mt)),delta),dpty=dot(-unit(mt),delta))
def bins(v,e):
 # 0 undefined, 1 underflow, 2..N+1 physical, N+2 overflow.
 v=np.asarray(v); b=np.zeros(v.shape,dtype=np.int64); good=np.isfinite(v); x=v[good]
 i=np.searchsorted(e,x,side='right')-1; i[x==e[-1]]=len(e)-2
 b[good]=np.clip(i+2,1,len(e)+1); return b

def hist_modes(values,mode,sel,edges):
 nb=len(edges)+2; return np.bincount(mode[sel]*nb+bins(values[sel],edges),minlength=len(MODES)*nb).reshape(len(MODES),nb)
