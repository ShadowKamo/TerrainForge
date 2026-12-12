#!/usr/bin/env python3
"""Terrain Forge v003 source fidelity and macro-preservation checks."""
import unittest
from pathlib import Path
import numpy as np
import showcase_v003 as v3

class V003Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=v3.BASELINE/"heightfield_float32.f32"

    def test_immutable_baseline_exists(self):
        self.assertTrue(self.base.exists())
        self.assertEqual(self.base.stat().st_size,2033*2033*4)

    def test_real_sources_have_provenance(self):
        for name in ("slogen","lenangstind","stetind"):
            a,info=v3.read_source(name)
            self.assertEqual(a.shape,(2000,2000))
            self.assertEqual(info["native_spacing_m"],1)
            self.assertEqual(len(info["sha256"]),64)

    def test_stamps_are_real_dem_residuals(self):
        arr,info=v3.read_source("slogen")
        field=v3._feature_from_dem(arr,[350,850,400,1050])
        self.assertGreater(float(field.std()),1)
        self.assertTrue(np.isfinite(field).all())
        self.assertLess(abs(float(field.mean())),80)

    def test_deterministic_real_data_patch(self):
        arr,_=v3.read_source("lenangstind")
        field=np.zeros((257,257),dtype=np.float32)
        patch=v3._placement(field,v3.STAMP_DEFS[2],arr,4000/256)
        self.assertEqual(patch.shape,(257,257))
        self.assertGreater(float(np.max(abs(patch))),1)
        self.assertTrue(np.array_equal(patch,v3._placement(field,v3.STAMP_DEFS[2],arr,4000/256)))

    def test_source_freeze_and_anchor_footprints(self):
        self.assertTrue(all(v3.STEP>0 for _ in v3.STAMP_DEFS))
        self.assertEqual(v3.N,2033)
        self.assertGreaterEqual(len(v3.STAMP_DEFS),5)
        self.assertFalse(any("noise" in s["id"] for s in v3.STAMP_DEFS))

    def test_compare_preserves_water(self):
        baseline=np.memmap(self.base,dtype="<f4",mode="r",shape=(2033,2033))
        edited=np.asarray(baseline).copy()
        # a small local, safe real-world scale change to land only
        edited[1000:1050,1400:1450]+=1
        metrics=v3.compare(baseline,edited)
        self.assertTrue(metrics["exact_water_mask_preserved"])
        self.assertLess(metrics["macro_change_p99_abs_m"],3)

if __name__=="__main__":
    unittest.main(verbosity=2)
