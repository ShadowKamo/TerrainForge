#!/usr/bin/env python3
"""Isolated source and held-out reconstruction checks; no writes."""
import unittest
from pathlib import Path
import numpy as np
import source_atlas as atlas
import residual_lab as lab

class VNextTests(unittest.TestCase):
 def test_source_inventory(self):
  src=atlas.sources()
  self.assertEqual(len(src),7)
  self.assertEqual(sum(k=='COP30' for k,_ in src),4)
  self.assertTrue(all(atlas.inspect(k,p)['valid_sample_fraction']>.8 for k,p in src))
 def test_contract(self):
  c=atlas.config()
  self.assertTrue(c['rules']['keep_sources_immutable'])
  self.assertTrue(c['rules']['reference_image_is_not_elevation'])
  self.assertTrue(c['rules']['compare_against_withheld_1m_truth'])
 def test_residual_coarse_preservation(self):
  root=Path(atlas.config()['source_paths']['norwegian_1m_root'])
  truth=lab.get_window(root/lab.NOR_FILES[2],720,890)
  donor=lab.get_window(root/lab.NOR_FILES[0],650,750)
  low=lab.coarse(truth)
  baseline,refined,_=lab.reconstruct(low,donor)
  self.assertEqual(refined.shape,(384,384))
  self.assertTrue(np.isfinite(refined).all())
  error=np.mean(abs(lab.resize(refined,low.shape[0],lab.cv2.INTER_AREA)-low))
  self.assertLess(float(error),1.0)
 def test_benchmark_reports_both_methods(self):
  report=lab.experiment()
  self.assertGreater(report['interpolated_control']['rmse_m'],0)
  self.assertGreater(report['transferred_real_residual']['rmse_m'],0)
  self.assertFalse(report['trained_AI_model'])

if __name__=='__main__':unittest.main(verbosity=2)
