"""Pure NumPy and cached-report tests; optional real Uproot/Awkward integration test."""
import tempfile
from pathlib import Path
import unittest
import json
import numpy as np
import fsi_definitions as fd
import fsi_validation as fv
import fsi_validation_plots as fp


class TestDefinitions(unittest.TestCase):
    def test_channels(self):
        np.testing.assert_array_equal(fd.pion_channel([0,1,0,0,1,2,0],[0,0,1,0,1,0,2],[0,0,0,1,0,0,1]),[0,1,2,3,4,4,4])
        np.testing.assert_array_equal(fd.expected_channel([-1,0,1,2,3,4,5,6,7,8,123]),[-1,-1,1,2,1,1,0,-1,4,3,-1])
    def test_windows(self):
        for entries in (1,2,9,10,11,99,100,1_000_001,10_000_000):
            for take in (1,max(1,entries//3),entries):
                rr=fv.choose_ranges(entries,take,10)
                self.assertEqual(sum(b-a for a,b in rr),take)
                self.assertTrue(all(0<=a<b<=entries for a,b in rr))
                self.assertTrue(all(b<=c for (_,b),(c,_) in zip(rr,rr[1:])))
    def test_joint_and_report(self):
        a=fv.Accumulator()
        a.n=6; a.fates.update({1:2,2:2,5:1,7:1}); a.channels.update({0:1,1:2,2:1,3:1,4:1})
        a.joint.update({(1,1):2,(2,2):1,(2,3):1,(5,0):1,(7,4):1})
        a.dist_joint.update({(1,1,0):2,(2,2,1):1,(2,3,1):1,(5,0,1):1,(7,4,1):1})
        a.photons_joint.update({(1,1,0):2,(2,2,0):1,(2,3,0):1,(5,0,0):1,(7,4,0):1})
        a.single_plus_breakup.update({(1,0,0):2}); a.pion_multiplicity.update({(1,0,0):2,(0,1,0):1,(0,0,1):1,(0,0,0):1,(2,0,0):1})
        a.diagnostics['code2_single_pim']=1; a.diagnostic_denominators['code2_single_pim']=2
        meta=dict(model='G4',energy=239,n_generated=6,n_abs=1,fate_counts={'1':2,'2':2,'5':1,'7':1})
        sig=dict(definition_version=fd.DEFINITION_VERSION,max_events=6,seed=42)
        r=a.report(meta,sig)
        mat=fp.joint_matrix(r,codes=[1,2,3,5]); np.testing.assert_allclose(mat[1],[0,0,50,50,0]); self.assertTrue(np.isnan(mat[2]).all())
        with tempfile.TemporaryDirectory() as td:
            fv.atomic_json(Path(td)/'G4_239_n6_seed42.json',r)
            rr=fv.load_reports(td,max_events=6)
            self.assertEqual(rr['G4',239]['n_scanned'],6)
            table=fp.report_tables(rr)['diagnostics']; self.assertEqual(table.iloc[0].fraction,.5)
            import matplotlib; matplotlib.use('Agg')
            fp.export(rr,Path(td)/'plots')
            self.assertEqual(len(list((Path(td)/'plots').glob('*.pdf'))),4)
            self.assertTrue((Path(td)/'plots'/'joint.csv').is_file())


try:
    import awkward as ak
    import uproot
    import analysis as ana
    import inclusive_topologies
    HAS_ROOT=True
except ImportError:
    HAS_ROOT=False


@unittest.skipUnless(HAS_ROOT,'Requires archived modules plus uproot/awkward')
class TestRootIntegration(unittest.TestCase):
    def test_scan(self):
        # 1: unscattered pion; 1: mislabeled single pi0; 2: DCEX with p;
        # 5: absorption; 7: multipion; 3: emitted nucleon; 99: unknown code.
        pdgs=[[211],[111],[-211,2212],[2212,2112],[211,111],[211,2112],[]]
        fates=np.array([1,1,2,5,7,3,99],dtype=np.int32)
        px=[[0.],[0.],[0.,0.],[0.,0.],[0.,0.],[.02,0.],[]]
        py=[[0.]*len(row) for row in pdgs]
        pz=[[np.sqrt((fd.MASS[211]+239.)**2-fd.MASS[211]**2)/1000.],[.1],[.05,.1],[.05,.1],[.07,.08],[.3,.05],[]]
        energy=[[np.sqrt((fd.MASS[code]/1000.)**2+x*x+y*y+z*z) for code,x,y,z in zip(pp,xx,yy,zz)] for pp,xx,yy,zz in zip(pdgs,px,py,pz)]
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'gntp.inuke.239.ginuke.root'
            data={'probe_fsi':fates,'nh':np.array([len(p) for p in pdgs],dtype=np.int32),
                  'pdgh':ak.Array(pdgs),'Eh':ak.Array(energy),'pxh':ak.Array(px),'pyh':ak.Array(py),'pzh':ak.Array(pz),
                  'probe':np.full(len(fates),211),'tgt':np.full(len(fates),1000180400),'ke':np.full(len(fates),.239),
                  'dist':np.array([-1.,1.,1.,1.,1.,1.,1.]),'iev':np.arange(len(fates))}
            with uproot.recreate(root) as f:
                tree=f.mktree('ginuke',{k:(v.type.content if isinstance(v,ak.Array) else v.dtype) for k,v in data.items()})
                tree.extend(data)
            meta=dict(model='G4',energy=239,n_generated=len(fates),n_abs=1,files=[str(root)],
                      fate_counts={str(int(k)):int(v) for k,v in zip(*np.unique(fates,return_counts=True))})
            r=fv.scan(meta,td,max_events=0,examples=3)
            self.assertTrue(r['full_scan']); self.assertEqual(r['joint']['2,3'],1)
            self.assertEqual(r['diagnostics']['code2_single_pim'],1)
            self.assertEqual(r['diagnostics']['code1_not_single_pip'],1)
            self.assertEqual(r['diagnostics']['code3_with_emitted_baryon'],1)
            self.assertEqual(r['diagnostics']['unmapped_code'],1)
            self.assertEqual(r['diagnostics']['code1_single_pip_ke_changed'],0)
            self.assertEqual(r['examples']['code2_single_pim'][0]['entry'],2)
            r2=fv.scan(meta,td,max_events=0,examples=3)
            self.assertEqual(r,r2)
            part=fv.scan(meta,td,max_events=3,examples=1)
            self.assertEqual(part['n_scanned'],3); self.assertFalse(part['full_scan'])


if __name__=='__main__': unittest.main(verbosity=2)
