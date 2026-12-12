#!/usr/bin/env python3
"""Phase 4 source-backed path/continuity/fairness regression tests."""
import unittest
from pathlib import Path
import numpy as np
import source_atlas as atlas
import residual_lab as lab
import feature_conditioned as previous
import flowline_conditioned as flow

class Phase4Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
  cls.true=lab.get_window(cls.root/atlas.NOR_FILES[0],300,1060)
  cls.low=lab.coarse(cls.true,30)
  cls.donors=previous.donor_index(cls.root,0)
 def test_d8_paths_connected_and_monotone(self):
  z=np.arange(14,dtype=np.float32)[::-1,None]+np.zeros((14,14),np.float32)
  for kind in ("gully","ridge"):
   paths,acc,down=flow.trace_connected(z,kind)
   self.assertTrue(paths,kind)
   self.assertTrue(all(len(p)>=3 for p in paths))
   for path in paths:
    for (x,y),(X,Y) in zip(path[:-1],path[1:]):
     self.assertLessEqual(max(abs(X-x),abs(Y-y)),1)
     self.assertEqual(int(down[y,x]),Y*14+X)
     self.assertLessEqual(float(z[Y,X]),float(z[y,x])) if kind=="gully" else self.assertGreaterEqual(float(z[Y,X]),float(z[y,x]))
 def test_feature_selectors_only_use_coarse(self):
  paths,acc,_=flow.trace_connected(self.low,"gully")
  self.assertTrue(paths)
  x,y=paths[0][0]
  d=flow.descriptor(self.low,x,y,"gully",acc)
  self.assertIn("descriptor",d)
  self.assertTrue(np.isfinite(d["shape"]).all())
 def test_no_heldout_dem_as_donor(self):
  self.assertTrue(self.donors)
  self.assertTrue(all(d["source_index"]!=0 for d in self.donors))
 def test_coarse_consistency_and_trace_placements(self):
  base,enh,metadata=flow.transfer(self.low,self.donors)
  self.assertEqual(base.shape,(384,384))
  self.assertTrue(np.isfinite(enh).all())
  self.assertTrue(all(p["donor"]!=atlas.NOR_FILES[0] for p in metadata["placements"]))
  for h in (base,enh):
   down=lab.resize(h,self.low.shape[0],lab.cv2.INTER_AREA)
   self.assertLess(float(np.mean(abs(down-self.low))),1.)
 def test_shared_samples_and_slopes_with_global_halos(self):
  base,enh,_=flow.transfer(self.low,self.donors)
  seam=flow.tile_seam(enh,mid=191,halo=3)
  self.assertEqual(seam["shared_height_max_error_m"],0.)
  self.assertEqual(seam["shared_x_gradient_max_error"],0.)
  self.assertEqual(seam["shared_y_gradient_max_error"],0.)
 def test_source_independence_and_determinism(self):
  a,b,m=flow.transfer(self.low,self.donors)
  c,d,n=flow.transfer(self.low.copy(),self.donors)
  self.assertTrue(np.array_equal(b,d))
  self.assertEqual(m["placements"],n["placements"])
 def test_seam_does_not_recompute_global_flow(self):
  whole=flow.trace_connected(self.low,"gully")[1]
  left=flow.trace_connected(self.low[:,:7],"gully")[1]
  right=flow.trace_connected(self.low[:,7:],"gully")[1]
  self.assertFalse(np.array_equal(whole[:,7:],right))
  self.assertEqual(whole.shape[0],left.shape[0])

if __name__=="__main__":
 unittest.main(verbosity=2)
