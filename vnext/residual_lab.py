#!/usr/bin/env python3
"""Held-out 1m DEM reconstruction experiment: interpolation vs transferred residual.

No training, no generated noise, no writes. A bad donor is reported honestly.
"""
from __future__ import annotations
import sys,json,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vendor'))
import cv2,numpy as np,rasterio
from source_atlas import config,NOR_FILES

def get_window(p,x,y,n=384):
 with rasterio.open(p) as ds:
  if ds.crs.to_epsg()!=25833 or ds.count!=1:raise ValueError('Source not projected 1m DEM')
  if x<0 or y<0 or x+n>ds.width or y+n>ds.height:raise ValueError('Bad window')
  m=ds.read(1,masked=True,window=rasterio.windows.Window(x,y,n,n))
  a=np.asarray(m.astype('float32').filled(np.nan),dtype=np.float32)
  if np.isfinite(a).mean()<.95:raise ValueError('Damaged DEM window')
  a[~np.isfinite(a)]=float(np.nanmedian(a))
  return a
def resize(a,n,method=cv2.INTER_CUBIC):
 return cv2.resize(np.ascontiguousarray(a,dtype=np.float32),(n,n),interpolation=method)
def coarse(a,spacing=30):
 return resize(a,max(3,round((a.shape[0]-1)/spacing)+1),cv2.INTER_AREA)
def residual(donor):
 return donor-resize(coarse(donor),donor.shape[0])
def select_donor(controls,donors):
 # Only coarse data available; never inspect held-out target for selection.
 def sig(a):
  q=resize(a,24)
  dx=cv2.Sobel(q,cv2.CV_32F,1,0,ksize=3)
  dy=cv2.Sobel(q,cv2.CV_32F,0,1,ksize=3)
  return np.array([q.std(),np.hypot(dx,dy).mean(),cv2.Laplacian(q,cv2.CV_32F).std()],dtype=np.float32)
 t=sig(controls)
 scores=[float(np.linalg.norm((sig(coarse(d))-t)/np.maximum(abs(t),1))) for d in donors]
 return int(np.argmin(scores)),scores
def enforce_coarse(z,controls,iters=4):
 out=z.copy()
 for i in range(iters):
  err=controls-resize(out,controls.shape[0],cv2.INTER_AREA)
  out+=resize(err,out.shape[0])
 return out
def reconstruct(controls,donor,target_n=384):
 base=resize(controls,target_n)
 r=residual(resize(donor,target_n))
 gy,gx=np.gradient(base)
 sl=np.hypot(gx,gy)
 mask=np.clip(sl/max(np.percentile(sl,75),.1),0,1)
 donor_energy=np.percentile(abs(r),90)
 target_energy=np.percentile(abs(np.diff(base,axis=0)),90)
 strength=float(np.clip(target_energy/max(donor_energy,.01),.15,.9))
 candidate=base+r*mask*strength
 return base,enforce_coarse(candidate,controls),strength
def metric(truth,z,controls):
 dy,dx=np.gradient(z)
 ty,tx=np.gradient(truth)
 return {'rmse_m':round(float(np.sqrt(np.mean((truth-z)**2))),3),
         'slope_gradient_mae':round(float(np.mean(np.hypot(dy-ty,dx-tx))),4),
         'coarse_mae_m':round(float(np.mean(abs(resize(z,controls.shape[0],cv2.INTER_AREA)-controls))),4)}
def experiment():
 c=config();root=Path(c['source_paths']['norwegian_1m_root']);n=int(c['holdout_window_m'])
 truth=get_window(root/NOR_FILES[2],720,890,n)
 donors=[get_window(root/NOR_FILES[0],650,750,n),get_window(root/NOR_FILES[1],1020,650,n)]
 controls=coarse(truth,c['coarse_control_resolution_m'])
 index,scores=select_donor(controls,donors)
 baseline,hybrid,strength=reconstruct(controls,donors[index],n)
 return {'heldout_source':NOR_FILES[2],'donors':[NOR_FILES[0],NOR_FILES[1]],
 'chosen_donor':NOR_FILES[index],'match_scores':[round(s,3) for s in scores],
 'window_size_m':[n,n],'control_samples_per_axis':int(controls.shape[0]),
 'residual_scale':round(strength,3),
 'interpolated_control':metric(truth,baseline,controls),
 'transferred_real_residual':metric(truth,hybrid,controls),
 'trained_AI_model':False,'modified_source_files':False}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true',required=True)
 ap.parse_args();print(json.dumps(experiment(),indent=2))
if __name__=='__main__':main()
