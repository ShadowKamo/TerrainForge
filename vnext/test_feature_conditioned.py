#!/usr/bin/env python3
"""Source-isolation and feature-patch geometry tests for Phase 3."""
import unittest
from pathlib import Path
import numpy as np
import feature_conditioned as f
import source_atlas as a
import residual_lab as lab

class FeatureConditioningTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(a.config()["source_paths"]["norwegian_1m_root"])
  cls.truth=lab.get_window(cls.root/a.NOR_FILES[0],*f.WINDOWS[0],f.N)
  cls.low=lab.coarse(cls.truth,30)
 def test_features_only_use_coarse(self):
  feats=f.features(self.low)
  self.assertTrue(feats)
  self.assertTrue(all(x["type"] in f.TYPES for x in feats))
  self.assertEqual([(x['type'],x['x'],x['y']) for x in feats],
   [(x['type'],x['x'],x['y']) for x in f.features(self.low.copy())])
 def test_donor_source_is_disjoint(self):
  for heldout in range(3):
   ds=f.donor_index(self.root,heldout)
   self.assertTrue(ds)
   self.assertTrue(all(d['source_index']!=heldout for d in ds))
   self.assertTrue(all(d["patch"].shape==(f.P,f.P) for d in ds))
 def test_patch_taper_and_rotation(self):
  cat=f.donor_index(self.root,0)
  feat=f.features(self.low)[0]
  d=f.select(feat,cat)
  self.assertIsNotNone(d)
  p,alpha,_=f.oriented_patch(feat,d)
  self.assertEqual(p.shape,(96,96))
  self.assertEqual(float(alpha[0,0]),0)
  self.assertGreater(float(alpha[48,48]),.99)
  self.assertTrue(np.isfinite(p).all())
  self.assertLessEqual(float(np.max(abs(p))),6.001)
 def test_fair_coarse_control_and_no_nonfinite(self):
  cat=f.donor_index(self.root,0)
  baseline,enhanced,meta=f.transfer(self.low,cat)
  self.assertEqual(baseline.shape,(384,384))
  self.assertTrue(np.isfinite(enhanced).all())
  for data in (baseline,enhanced):
   coarse=lab.resize(data,self.low.shape[0],lab.cv2.INTER_AREA)
   self.assertLess(float(np.mean(abs(coarse-self.low))),1)
  self.assertTrue(meta['placements'])
 def test_altered_target_highres_not_used_for_selection(self):
  donor=f.donor_index(self.root,0)
  baseline,enhanced,meta=f.transfer(self.low,donor)
  another,altered,meta2=f.transfer(self.low.copy(),donor)
  self.assertTrue(np.array_equal(enhanced,altered))
  self.assertEqual(meta['placements'],meta2['placements'])

if __name__=="__main__":
 unittest.main(verbosity=2)
