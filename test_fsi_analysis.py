#!/usr/bin/env python3
"""Synthetic tests for Stage 2; core needs only numpy, plotting needs matplotlib."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
import fsi_analysis as fa
import fsi_definitions as fd


def fixture():
    # (PDG, KE, px, py, pz); build self-consistent momenta except
    # nuclear recoil (mass not used by this classification).
    T=239.; pin=np.sqrt(T*(T+2*fd.MASS[211]))
    def part(code,t,theta=0):
        p=np.sqrt(t*(t+2*fd.MASS[code]));return code,t+fd.MASS[code],p*np.sin(theta),0.,p*np.cos(theta)
    def ar(px=0,pz=0):return 1000180400,37200.,px,0.,pz
    changed=part(211,200,.4)
    events=[ [part(2212,20),part(2112,5)], [part(111,100),part(2212,50)],
      [part(-211,100),part(2112,30)], [part(211,30),part(111,30)],
      [part(211,T)], [part(211,T),ar()], [changed,part(2212,20)],
      [changed,ar(),(22,2.,0.,0.,2.)], [changed,ar(-changed[2],pin-changed[4])],
      [changed,ar()], [part(211,T),part(2212,5)]]
    ids=np.repeat(np.arange(len(events)),list(map(len,events)));a=np.array([p for ev in events for p in ev]);
    return ids,a[:,0].astype(np.int64),*a[:,1:].T,np.full(len(events),T),np.array([5,2,2,7,1,4,4,4,4,4,4])

class Test(unittest.TestCase):
    def test_channels(self):
        ch,*_=fa.classify(*fixture());np.testing.assert_array_equal(ch,[0,1,2,3,4,4,5,6,7,8,8])
    def test_counts(self):
        a=fa.Accumulator((0,5,30));a.update(*fixture());a.validate()
        self.assertEqual(a.n,11);self.assertEqual(a.channels['no_interaction_like'],2)
        self.assertEqual(a.topologies['absorption',0][(1,1,0,0,0,0,0,0,0)],1)
        self.assertEqual(a.topologies['absorption',30][(0,0,0,0,0,0,0,0,0)],1)
        self.assertEqual(a.topologies['cex',30][(1,0,0,0,0,0,0,1,0)],1)
        self.assertEqual(a.h['pion_production|0|particle_pip_ke'].sum(),1)
        self.assertEqual(a.h['pion_production|0|sublead_pion_ke'].sum(),1)
        self.assertEqual(a.h['absorption|0|lead_pion_ke'].sum(),0)
        # repeat to test accumulation rather than per-chunk replacement
        a.update(*fixture());a.validate();self.assertEqual(a.n,22)
    def test_cache_plots(self):
        import matplotlib;matplotlib.use('Agg')
        import fsi_plots as fp
        a=fa.Accumulator((0,5,30));a.update(*fixture());a.validate()
        meta=a.metadata();meta.update(model='G4',energy=239,thresholds=[0,5,30],signature={'version':fa.VERSION},full_statistics=False)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'G4_239.npz';np.savez_compressed(p,metadata=json.dumps(meta),**a.h)
            samples=fp.load_samples(d,['G4'],[239],allow_partial=True)
            self.assertEqual(fp.channel_n(meta,'scattering_combined'),3)
            self.assertEqual(sum(fp.topology(samples['G4',239],'scattering_combined',30).values()),3)
            h,f=fp.hist(samples['G4',239],'scattering_combined',0,'lead_pion_ke');self.assertEqual(h.sum(),3)
            for name,func in [('rates',lambda p:fp.plot_rates(samples,path=p)),('one',lambda p:fp.plot_1d(samples,'scattering_combined',239,'lead_pion_ke',path=p)),('two',lambda p:fp.plot_2d(samples,'scattering_combined',239,'pion_ke_vs_baryon_ke',path=p)),('topo',lambda p:fp.plot_topologies(samples,'scattering_combined',239,0,fp.global_order(samples,'scattering_combined',0),path=p)),('mult',lambda p:fp.plot_multiplicities(samples,'scattering_combined',239,0,path=p)),('pn',lambda p:fp.plot_pn(samples,'scattering_combined',239,0,path=p))]:
                target=Path(d)/f'{name}.pdf';func(target);self.assertGreater(target.stat().st_size,1000)
        import matplotlib.pyplot as plt
        self.assertEqual(plt.get_fignums(),[])

if __name__=='__main__':unittest.main()
