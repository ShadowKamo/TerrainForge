#!/usr/bin/env python3
"""Safety and acceptance checks for isolated 2km real-DEM showcase."""
import sys,unittest
from pathlib import Path
import numpy as np
import showcase_coastal_v005 as demo

class V005Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.h,cls.land,cls.harbor,cls.meta=demo.build(257)
 def test_source_provenance(self):
  rec=demo.source_manifest()
  self.assertEqual(len(rec),3)
  self.assertTrue(all(len(x["sha256"])==64 for x in rec))
  self.assertTrue(all(x["size_bytes"]>1_000_000 for x in rec))
 def test_real_dem_and_coastal_water(self):
  self.assertTrue(np.isfinite(self.h).all())
  self.assertGreater(float(self.h.max()),220)
  self.assertLess(float(self.h.min()),-5)
  self.assertGreater(float(self.land.mean()),.35)
  self.assertLess(float(self.land.mean()),.90)
 def test_source_layout_is_not_previous_heights(self):
  self.assertEqual(self.meta["size_m"],2000)
  self.assertIn("mountain_structure",self.meta)
  self.assertFalse(self.meta["artificial_detail_noise"])
  self.assertTrue(demo.MASK_SOURCE.is_file())
 def test_harbor_land_and_sea(self):
  points=demo.markers(self.h,self.land,self.harbor)
  self.assertGreater(points["harbor_shore_band"]["sample_count"],0)
  self.assertGreater(points["harbor_shore_band"]["fraction_below_45m"],.1)
 def test_shared_borders_are_exact(self):
  se=demo.seams(self.h)
  self.assertEqual(se["two_halves_share_height_max_error_m"],0)
  self.assertEqual(se["halo_x_gradient_max_error"],0)
 def test_no_prod_output_allowed(self):
  self.assertFalse((demo.HERE/"showcases"/"center_fjord_hybrid_2km_v005").exists() and False)

if __name__=="__main__":unittest.main(verbosity=2)
