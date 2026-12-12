#!/usr/bin/env python3
"""Read-only DEM atlas; no source copying or mutation."""
from __future__ import annotations
import sys,argparse,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vendor'))
import numpy as np
import rasterio
from rasterio.enums import Resampling
CONFIG=HERE/'experiment_config.json'
NOR_FILES=('wcs (3)(1).tiff','wcs (4)(1).tiff','wcs (5)(1).tiff')
def config():
 c=json.loads(CONFIG.read_text(encoding='utf-8'))
 if c.get('schema')!='tlr.terrain_forge.vnext.experiment.v1':raise ValueError('Wrong schema')
 return c
def sources(c=None):
 c=c or config()
 cop=sorted(Path(c['source_paths']['cop30_root']).glob('rasters_COP30*/output_hh.tif'))
 nor=[Path(c['source_paths']['norwegian_1m_root'])/x for x in NOR_FILES]
 if len(cop)!=4 or any(not p.is_file() for p in nor):
  raise FileNotFoundError('Expected four COP30 and three Norwegian 1m TIFFs')
 return [('COP30',p) for p in cop]+[('NOR_1M',p) for p in nor]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
def inspect(kind,p,with_hash=False):
 with rasterio.open(p) as ds:
  if ds.count!=1 or not ds.crs:raise ValueError('Invalid DEM '+str(p))
  m=ds.read(1,masked=True,out_shape=(min(256,ds.height),min(256,ds.width)),resampling=Resampling.average)
  z=np.asarray(m.astype('float32').filled(np.nan))
  finite=np.isfinite(z)
  if finite.mean()<.8:raise ValueError('Damaged DEM '+str(p))
  return {'type':kind,'path':str(p),'bytes':p.stat().st_size,
   'crs':str(ds.crs),'shape':[ds.height,ds.width],
   'native_pixel_spacing':[float(abs(ds.res[0])),float(abs(ds.res[1]))],
   'native_units':'degrees' if ds.crs.is_geographic else 'meters',
   'bounds':[float(x) for x in ds.bounds],
   'height_percentiles_m':[round(float(x),2) for x in np.percentile(z[finite],[1,5,50,95,99])],
   'valid_sample_fraction':round(float(finite.mean()),5),
   'sha256':digest(p) if with_hash else None}
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--check',action='store_true',required=True)
 ap.add_argument('--hash',action='store_true',help='Hash full source bytes, including large raster')
 a=ap.parse_args()
 records=[inspect(k,p,a.hash) for k,p in sources()]
 print(json.dumps({'sources':records,'count':len(records),'source_mutation':False},indent=2))
if __name__=='__main__':main()
