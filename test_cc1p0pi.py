"""Pure NumPy synthetic checks; no Fermilab files or ROOT dependencies needed."""
import numpy as np
from cc1p0pi_common import *
from neutrino_cc1p0pi import stage,validate,accumulate_selections

def test():
 # Event 0: one p; 1: second p above upper limit; 2: charged pion below KE cut;
 # 3: pi0; 4: heavy meson; 5: proton below threshold; 6: 2 protons above threshold;
 # 7: only proton above upper limit; 8: mu below threshold; 9: no hadrons.
 records=[[(2212,.4)],[(2212,.4),(2212,1.2)],[(2212,.4),(211,.1)],[(2212,.4),(111,.03)],[(2212,.4),(321,.1)],[(2212,.2)],[(2212,.4),(2212,.4)],[(2212,1.2)],[(2212,.4)],[]]
 codes=np.array([c for r in records for c,p in r]); ps=np.array([p for r in records for c,p in r]); event=np.repeat(np.arange(len(records)),[len(r) for r in records]); p=np.column_stack([ps,np.zeros(len(ps)),np.zeros(len(ps))]); mass=np.where(codes==2212,MP,np.where(codes==321,.493677,MPI)); e=np.sqrt(ps**2+mass**2); heavy=codes==321
 mu=np.tile([-.25,0,.4],(10,1)); mu[8]=[0,0,.05]; el=np.sqrt(norm(mu)**2+MMU**2); z=np.tile([0.,0.,1.],(10,1)); f=(codes,event,e,p,heavy,np.isin(codes,[2212,211,111,321]),10)
 sel,t,v=stage(f,SELECTIONS['p50_pi50'],mu,el,z); assert np.flatnonzero(sel).tolist()==[0,2,7]; assert t[3]==7 and t[4]==9 and t[6]==2
 sel,t,v=stage(f,SELECTIONS['sbnd_cc1p0pi'],mu,el,z); assert np.flatnonzero(sel).tolist()==[0]
 sel,t,v=stage(f,SELECTIONS['p50_strict0pi'],mu,el,z); assert np.flatnonzero(sel).tolist()==[0,7]
 assert np.isclose(v['dpt'][0],.15); assert np.isclose(v['dalpha'][0],0); assert np.isclose(v['dpty'][0],.15); assert np.isclose(v['dphi'][0],0)
 assert bins(np.array([np.nan,-1.,0.,1.,2.]),np.array([0.,.5,1.])).tolist()==[0,1,2,3,4]
 h=hist_modes(np.array([np.nan,0,1,2]),np.array([0,1,2,3]),np.ones(4,bool),np.array([0.,1.])); assert h.sum()==4 and h[0,0]==1 and h[3,-1]==1
 # Multi-proton records, out-of-order momentum, soft protons/pions, neutrons,
 # vetoed pion/meson, and a charged baryon. Selection uses the same masks for all definitions.
 records=[[(2212,.4),(2212,.6)],[(2212,.4),(2212,.6),(2212,.5)],[(2212,.4)]*4,[(2212,.4),(2212,.2),(211,.1),(2112,.5)],[(2212,.4),(3222,.2)],[],[(2212,.2)]]
 codes=np.array([c for r in records for c,p in r]); ps=np.array([p for r in records for c,p in r]); event=np.repeat(np.arange(len(records)),[len(r) for r in records]); p=np.column_stack([ps,np.zeros(len(ps)),np.zeros(len(ps))]); mass=np.select([codes==2212,codes==2112,codes==3222],[MP,.939565,1.18937],default=MPI); e=np.sqrt(ps**2+mass**2)
 n=len(records); mu=np.tile([-.25,0,.4],(n,1)); el=np.sqrt(norm(mu)**2+MMU**2); z=np.tile([0.,0.,1.],(n,1)); f=(codes,event,e,p,np.zeros(len(codes),bool),codes!=2112,n)
 expected={'':[3,4],'_2p':[0],'_3p':[1],'_4plusp':[2],'_Np':[0,1,2,3,4],'_Mp':[0,1,2]}
 for suffix,idx in expected.items():
  sel,t,v=stage(f,'p50_pi50'+suffix,mu,el,z); assert np.flatnonzero(sel).tolist()==idx,(suffix,sel)
 assert np.isclose(v['p_p'][0],.6) and np.isclose(v['p2_p'][0],.4)
 assert np.isclose(v['dpt'][0],.35) and np.isclose(v['total_dpt'][0],.75)
 assert np.isclose(v['total_dpt'][3],.15) and np.isclose(v['visible_dpt'][3],.15) and np.isclose(v['visible_all_dpt'][3],.45)
 assert np.isclose(v['visible_dpt'][4],.35) and np.isclose(v['total_dpt'][4],.15)
 assert np.isnan(v['p2_p'][3]) and np.isnan(v['total_dpt'][5])
 assert np.isclose(v['sum_p_ke'][0],np.sqrt(MP**2+.4**2)+np.sqrt(MP**2+.6**2)-2*MP)
 # Empty CC chunk, and nonempty chunk with no selected protons.
 empty=(np.array([],int),np.array([],int),np.array([]),np.empty((0,3)),np.array([],bool),np.array([],bool),1)
 sel,t,v=stage(empty,'p50_pi50_Np',mu[:1],el[:1],z[:1]); assert not sel.any() and np.isnan(v['dpt'][0])
 empty=(*empty[:-1],0); sel,t,v=stage(empty,'p50_pi50_Np',mu[:0],el[:0],z[:0]); assert len(sel)==0
 # Make the post-FSI collection swap 1p/2p events, preserving the selected inclusive population.
 perm=np.array([3,1,2,0,4,5,6]); post=(codes,perm[event],e,p,np.zeros(len(codes),bool),codes!=2112,n)
 mode=np.arange(n)%len(MODES); sels=[s for s in DEFAULT_SELECTIONS if s!='sbnd_cc1p0pi']
 d={'audit':np.array([n,n,0]),'mode_cc':np.bincount(mode,minlength=len(MODES)),'qc_n':np.array([0]),'qc_closure':np.zeros(2)}
 for k,(_,edges) in QC.items(): d['qc/'+k]=np.zeros(len(edges)+2,dtype=int)
 accumulate_selections(d,f,post,mu,el,z,mode,sels); validate(d,sels)
 assert d['p50_pi50/membership'][0].sum()==1 and d['p50_pi50/membership'][3].sum()==1
 assert d['p50_pi50_Np/membership'][0].sum()==0 and d['p50_pi50_Np/membership'][3].sum()==0
 # Intentional corruption must fail validation.
 d['p50_pi50_Np/dpt'][0,0,0]+=1
 try: validate(d,sels)
 except AssertionError: pass
 else: raise AssertionError('failed to detect histogram inconsistency')
 d['p50_pi50_Np/dpt'][0,0,0]-=1
 print('PASS: stage-marginal histogram closure, crossing multiplicities, retained muon consistency, corruption detection')
 print('PASS: multiplicity masks, ranking, system sums, soft-particle thresholds, neutrons, undefined ranks and empty chunks')
 print('PASS: selections, upper-bound veto, pion/meson veto, TKI signs, flow bins, mode histogram')
 return d,sels
if __name__=='__main__': test()
