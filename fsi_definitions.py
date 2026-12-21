"""Shared definitions for pi+--Ar ginuke studies. No input or plotting side effects.

The labels are provisional *converter* categories, not GHEP rescatter enums.
Final-state categories describe recorded pions, not microscopic mechanisms.
"""
import numpy as np

DEFINITION_VERSION = 1
ACTIVE_MODELS = ('hA2018', 'hA2025', 'hN2018', 'hN2025', 'INCLv5', 'G4')
RERUN_MODELS = ('INCLv5', 'G4')
ENERGIES = (70, 118, 162, 239, 330)
STYLES = {'hA2018': ('black','--'), 'hA2025': ('black','-'),
          'hN2018': ('red','--'), 'hN2025': ('red','-'),
          'INCLv5': ('blue','--'), 'G4': ('green','-')}
FATE_NAMES = {0:'Undefined', 1:'No interaction', 2:'Charge exchange',
              3:'Elastic', 4:'Inelastic', 5:'Absorption', 6:'Knockout',
              7:'Pion production', 8:'Double CEX'}
CHANNEL_NAMES = ('0pi', '1pi+', '1pi0', '1pi-', '>=2pi')
CHANNEL_LABELS = ('0π', '1π⁺', '1π⁰', '1π⁻', '≥2π')
# Stable p/n/cluster masses match analysis.py. All masses in MeV/c^2.
SPECIES = {'p':2212, 'n':2112, 'd':1000010020, 't':1000010030,
           'he3':1000020030, 'alpha':1000020040, 'pip':211, 'pi0':111, 'pim':-211}
MASS = {2212:938.2720813, 2112:939.5654133, 1000010020:1875.612943,
        1000010030:2808.921132, 1000020030:2808.391607, 1000020040:3727.379406,
        211:139.57039, -211:139.57039, 111:134.9768}
TOPOLOGY_FIELDS = tuple(SPECIES)
BARYON_THRESHOLDS = (0,5,10,20,30,50)
PION_THRESHOLDS = (0,)
# Truth identity at 0; strict T > cut for positive thresholds, total particle KE.
# The legacy absorption kinematics uses KE/A for light-ion cuts; do not conflate.
KE_EDGES = np.arange(0.,3000.1,2.)
MOMENTUM_EDGES = np.arange(0.,3000.1,5.)
COSTH_EDGES = np.linspace(-1.,1.,101)
# These tolerances flag events for inspection; they never redefine a fate.
KE_SHIFT_MEV = 0.1
DEFLECTION_1_MINUS_COS = 1.e-6
MASS_SHELL_RESIDUAL_MEV = 1.0
NEGATIVE_KE_MEV = -0.1


def fate_label(code):
    return f'{code}: {FATE_NAMES.get(int(code), "Unmapped")}'


def pion_channel(nplus, nzero, nminus):
    """Return exclusive integer categories (index into CHANNEL_NAMES)."""
    p,z,m = np.broadcast_arrays(nplus,nzero,nminus)
    if np.any((p<0)|(z<0)|(m<0)):
        raise ValueError('Negative multiplicity')
    total=p+z+m
    out=np.zeros(total.shape,dtype=np.int8)
    out[(total==1)&(p==1)]=1
    out[(total==1)&(z==1)]=2
    out[(total==1)&(m==1)]=3
    out[total>=2]=4
    return out


def expected_channel(fate):
    """Nominal correspondence only; -1 denotes no assumed correspondence."""
    f=np.asarray(fate)
    out=np.full(f.shape,-1,dtype=np.int8)
    for code,ch in ((1,1),(2,2),(3,1),(4,1),(5,0),(7,4),(8,3)):
        out[f==code]=ch
    return out
