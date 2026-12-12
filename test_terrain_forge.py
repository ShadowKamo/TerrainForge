#!/usr/bin/env python3
"""Isolated Terrain Forge smoke tests. No full generation or Unreal operations."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import terrain_forge as tf

class TerrainForgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=tf.load_config()
        xy=np.linspace(-1,1,65,dtype=np.float32)
        x,y=np.meshgrid(xy,xy)
        cls.source=(680*np.exp(-3*(x*x+y*y))+180*np.exp(-10*((x-.2)**2+(y+.35)**2))).astype(np.float32)

    def test_four_distinct_recipes(self):
        self.assertEqual(set(self.c["worlds"]),set("ABCD"))
        self.assertEqual(len({w["seed"] for w in self.c["worlds"].values()}),4)
        self.assertEqual(self.c["world_extent_m"],16000)
        self.assertEqual(self.c["logical_authoring_region_m"],500)

    def test_karelski_entire_16km_world(self):
        d=self.c["worlds"]["D"]
        self.assertIn("entire image 16km",d["name"])
        self.assertEqual(d["protected_water_zones"][0]["center"],[.94,.46])

    def test_deterministic_generation_and_masks(self):
        w=self.c["worlds"]["B"]
        loaded={s["source"]:(self.source,{"synthetic_fixture":True}) for s in w["dem_sites"]}
        a,meta=tf.generate(w,129,loaded,None)
        b,_=tf.generate(w,129,loaded,None)
        self.assertTrue(np.array_equal(a,b))
        self.assertEqual(meta["resolution"],[129,129])
        self.assertGreater(meta["land_fraction"],.1)
        self.assertLess(meta["land_fraction"],.9)
        self.assertGreater(float(a.max()),500)
        self.assertLess(a[round(.9*128),round(.12*128)],0)
        masks=tf.masks(a,16000/128)
        self.assertEqual(set(masks),{"Rock","Coast","Alpine","Vegetation","Buildable"})
        self.assertTrue(all(x.shape==(129,129) and x.dtype==np.uint8 for x in masks.values()))

    def test_real_tiff_projection_and_hash(self):
        import rasterio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"fixture.tiff"
            with rasterio.open(p,"w",driver="GTiff",height=65,width=65,count=1,
                               dtype="float32",crs="EPSG:25833",
                               transform=from_origin(500000,7600000,1,1)) as dst:
                dst.write(self.source,1)
            arr,receipt=tf.real_dem(p)
            self.assertEqual(arr.shape,(65,65))
            self.assertEqual(receipt["crs"],"EPSG:25833")
            self.assertEqual(receipt["sha256"],tf.file_hash(p))

    def test_export_8_by_8_seams_and_no_overwrite(self):
        a=np.repeat(np.linspace(-160,450,129,dtype=np.float32)[:,None],129,axis=1)
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/"new"
            tf.safe_destination(target,[])
            tf.export(a,{"world_id":"fixture","not_approved_ue_import":True},target,tiled=True)
            full=np.fromfile(target/"world.r16",dtype="<u2").reshape(129,129)
            t00=np.fromfile(target/"World_x0_y0.r16",dtype="<u2").reshape(17,17)
            t10=np.fromfile(target/"World_x1_y0.r16",dtype="<u2").reshape(17,17)
            t01=np.fromfile(target/"World_x0_y1.r16",dtype="<u2").reshape(17,17)
            self.assertTrue(np.array_equal(t00[:,-1],t10[:,0]))
            self.assertTrue(np.array_equal(t00[-1,:],t01[0,:]))
            self.assertTrue(np.array_equal(t00,full[:17,:17]))
            with Image.open(target/"Weight_Rock.png") as img:
                self.assertEqual(img.size,(129,129))
            self.assertFalse(json.loads((target/"receipt.json").read_text())["unreal_import_verified"])
            with self.assertRaises(FileExistsError):tf.safe_destination(target,[])

    def test_missing_dem_refuses_to_generate(self):
        with self.assertRaises(ValueError):
            tf.generate(self.c["worlds"]["C"],129,{},None)

if __name__=="__main__":
    unittest.main(verbosity=2)
