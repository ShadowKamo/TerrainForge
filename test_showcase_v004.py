#!/usr/bin/env python3
"""Offline source and geology checks; full candidate only on explicit --generate."""
import unittest
import numpy as np
import showcase_v004 as v

class RebuildTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.old,cls.sources,cls.receipts,cls.oldsha=v.load()

 def test_sources_and_immutable_base(self):
  self.assertEqual(len(self.receipts),3)
  self.assertEqual(len(self.oldsha),64)
  self.assertEqual(self.old.shape,(2033,2033))
  self.assertEqual(set(self.sources),{"slogen","stetind","lenangstind"})
  self.assertTrue(all(x["crs"]=="EPSG:25833" for x in self.receipts))

 def test_independent_geologic_domains(self):
  lab=v.labels()
  self.assertEqual(set(np.unique(lab)),set(range(len(v.REGIONS))))
  self.assertEqual(lab.shape,self.old.shape)

 def test_dem_stamp_plane_detrending(self):
  d=v.extract_rock(self.sources["slogen"],(110,650,170,690))
  self.assertGreater(float(d.std()),4.0)
  self.assertTrue(np.isfinite(d).all())
  self.assertLess(abs(float(d.mean())),1e-2)

 def test_direct_raw_dem_sampling(self):
  r=v.REGIONS[4]
  x,y=np.meshgrid(np.linspace(2600,3300,48,dtype=np.float32),np.linspace(2300,3100,52,dtype=np.float32))
  z=v.sample_field(self.sources[r["source"]],r,x,y)
  self.assertEqual(z.shape,(52,48))
  self.assertGreater(float(z.std()),2)
  self.assertTrue(np.isfinite(z).all())

 def test_provenance_all_brushes(self):
  for ident,kind,source,crop,center,radii,rotation,cap in v.BRUSHES:
   self.assertTrue(source in self.sources)
   self.assertGreater(crop[1]-crop[0],300)
   self.assertGreater(crop[3]-crop[2],300)
   self.assertGreater(cap,1)
  self.assertGreater(len(v.BRUSHES),15)

 def test_isolated_brush_modifies_only_small_area(self):
  h=np.zeros((v.N,v.N),dtype=np.float32)
  masks={k:np.zeros_like(h,dtype=np.uint8) for k in set(b[1] for b in v.BRUSHES)}
  amp=v.apply_brush(h,self.sources,v.BRUSHES[0],masks)
  self.assertGreater(amp,1)
  self.assertLess(float((abs(h)>0.05).mean()),.1)
  self.assertGreater(int(masks["sea_cliff"].max()),200)

if __name__=="__main__":
 unittest.main(verbosity=2)
