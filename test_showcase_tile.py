#!/usr/bin/env python3
"""Offline smoke checks for showcase tile. Does not generate world files."""
import unittest
import numpy as np
from pathlib import Path
import showcase_tile as sh

class ShowcaseTests(unittest.TestCase):
    def test_sources_genuine_projected(self):
        a=sh.dem_inputs(sh.HERE/"Inputs",preview=True)
        self.assertEqual(set(a),{"slogen","lenangstind","stetind"})
        self.assertTrue(all(v.shape[0]>=300 for v,_ in a.values()))
        self.assertTrue(all(m["crs"]=="EPSG:25833" for _,m in a.values()))
    def test_real_dem_tile_not_random_bumps(self):
        src=sh.dem_inputs(sh.HERE/"Inputs",preview=True)
        h,meta=sh.generate(257,src)
        self.assertEqual(h.shape,(257,257))
        self.assertTrue(np.isfinite(h).all())
        self.assertGreater(h.max(),450)
        self.assertLess(h.min(),-25)
        self.assertGreater(meta["land_coverage"],.20)
        self.assertLess(meta["land_coverage"],.85)
        self.assertEqual(len(meta["source_receipts"]),3)
        self.assertFalse(meta.get("unreal_import_tested",False))
    def test_reproducibility(self):
        src=sh.dem_inputs(sh.HERE/"Inputs",preview=True)
        h1,_=sh.generate(257,src);h2,_=sh.generate(257,src)
        self.assertTrue(np.array_equal(h1,h2))
    def test_resolution_gate(self):
        src=sh.dem_inputs(sh.HERE/"Inputs",preview=True)
        with self.assertRaises(ValueError):sh.generate(280,src)
    def test_coordinate_anchor_inside(self):
        self.assertTrue(all(0<=v<=4000 for p in sh.ANCHORS.values() for v in p))

if __name__=="__main__":
    unittest.main(verbosity=2)
