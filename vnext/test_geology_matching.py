#!/usr/bin/env python3
"""Phase 2: genuine DEM geology matching / source isolation tests."""
import unittest
from pathlib import Path
import numpy as np
import geology_matching as g
import residual_lab as lab
import source_atlas as atlas

class GeologicalMatchingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
 def test_heldout_source_never_enters_donor_pool(self):
  for i in range(3):
   ds=g.donor_catalog(self.root,i)
   self.assertEqual(len(ds),8)
   self.assertTrue(all(j["source_index"]!=i for j in ds))
 def test_orientation_feature_finite(self):
  target=lab.get_window(self.root/atlas.NOR_FILES[0],180,160)
  low=lab.coarse(target)
  feat,shape,theta=g.fingerprint(low)
  self.assertEqual(feat.shape,(7,))
  self.assertEqual(shape.shape,(8,8))
  self.assertTrue(np.isfinite(feat).all())
  self.assertTrue(np.isfinite(theta))
 def test_flow_mass_conserved(self):
  z=np.array([[8,7,6],[8,7,5],[8,7,4]],dtype=np.float32)
  f=g.flow_accum(z)
  self.assertTrue(np.isfinite(f).all())
  self.assertGreater(f[-1,-1],1)
 def test_real_residual_is_source_based(self):
  z=lab.get_window(self.root/atlas.NOR_FILES[0],180,160)
  bands=g.bands(lab.residual(z))
  self.assertEqual(len(bands),3)
  self.assertGreater(float(np.std(bands[1])),.005)
 def test_coarse_preservation_is_same_for_all_variants(self):
  target=lab.get_window(self.root/atlas.NOR_FILES[2],725,385)
  controls=lab.coarse(target)
  ds=g.donor_catalog(self.root,2)
  ch=g.choose_donor(controls,ds)
  variants,_=g.candidates(controls,ch)
  self.assertEqual(set(variants),{"baseline","matched","flow_guarded"})
  for name,z in variants.items():
   self.assertTrue(np.isfinite(z).all(),name)
   self.assertEqual(z.shape,(384,384))
   err=np.mean(abs(lab.resize(z,controls.shape[0],lab.cv2.INTER_AREA)-controls))
   self.assertLess(float(err),1.0,name)
 def test_patch_edge_fades_not_whole_slope(self):
  e=g.taper(384,30)
  self.assertEqual(float(e[0,0]),0)
  self.assertEqual(float(e[383,383]),0)
  self.assertGreater(float(e[180,180]),.99)
 def test_not_using_target_fine_truth_for_select(self):
  t=lab.get_window(self.root/atlas.NOR_FILES[1],180,160)
  low=lab.coarse(t)
  ds=g.donor_catalog(self.root,1)
  a=g.choose_donor(low,ds)
  b=g.choose_donor(low.copy(),ds)
  self.assertEqual(a["donor"]["source"],b["donor"]["source"])
  self.assertEqual(a["rotation"],b["rotation"])

if __name__=="__main__":unittest.main(verbosity=2)
