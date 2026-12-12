#!/usr/bin/env python3
"""Terrain Forge v003: DEM-sourced geological meso refinement of immutable v002.

Work on a single 4km tile. Preserve coastline and macro composition.
New terrain detail only from real DEM residual patches or downhill-derived incisions.
No random/noise layer, no Unreal calls and no destructive writes.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
import numpy as np
import cv2
import rasterio
from scipy.ndimage import distance_transform_edt
from PIL import Image,ImageDraw
import showcase_tile as base

BASELINE=HERE/"showcase_runs"/"center_fjord_v002"
N=2033
EXTENT_M=4000.0
STEP=EXTENT_M/(N-1)
STAMP_DEFS=[
 # id, original DEM name, real source pixel crop, location/size in world m,
 # azimuth, blending strength, maximum displacement.
 {"id":"west_cliff_ribs","source":"slogen","crop":[100,1700,150,1780],
  "center":[825,1140],"radii":[1020,1320],"rotation_deg":-13,"strength":0.93,"cap_m":40},
 {"id":"west_valley_scarps","source":"slogen","crop":[420,1540,240,1690],
  "center":[1090,2280],"radii":[700,740],"rotation_deg":22,"strength":0.72,"cap_m":22},
 {"id":"east_mountain_rock","source":"lenangstind","crop":[80,1780,120,1760],
  "center":[3270,1120],"radii":[970,1450],"rotation_deg":16,"strength":0.95,"cap_m":45},
 {"id":"east_lower_spurs","source":"lenangstind","crop":[300,1600,320,1590],
  "center":[3290,2140],"radii":[800,900],"rotation_deg":-9,"strength":0.75,"cap_m":29},
 {"id":"fjord_head_ridge","source":"stetind","crop":[100,1830,100,1690],
  "center":[2190,470],"radii":[980,810],"rotation_deg":-24,"strength":0.84,"cap_m":34},
 {"id":"harbor_hill_benches","source":"lenangstind","crop":[680,1360,350,1370],
  "center":[2900,2675],"radii":[470,590],"rotation_deg":-13,"strength":0.17,"cap_m":5.5},
]

# Headwaters chosen for geological placement, not random. The trace algorithm
# follows the local downhill field and stops at sinks / water.
HEADWATERS_M=[
 (380,380),(650,300),(980,400),(1280,410),(1470,580),
 (3150,300),(3430,310),(3670,480),(3780,740),(3520,1280),
 (650,1330),(780,1520),(1050,1310),(3210,1550),(3530,1790),
 (850,2310),(980,2450),(3180,2280),(3490,2320),(3710,2520),
]

def read_source(name):
    p=HERE/"Inputs"/base.FILE_NAMES[name]
    with rasterio.open(p) as r:
        if r.crs.to_epsg()!=25833 or r.width!=2000 or r.height!=2000:
            raise ValueError(f"DEM changed/unrecognized {p}")
        a=r.read(1,masked=True).astype(np.float32)
        z=np.asarray(a.filled(np.nan),dtype=np.float32)
        if np.isfinite(z).mean()<.95:
            raise ValueError(f"Too many missing DEM values: {name}")
        z=np.nan_to_num(z,nan=float(np.nanmedian(z)))
    return z,{"source":name,"sha256":base.digest(p),
              "native_spacing_m":abs(r.transform.a),
              "crs":"EPSG:25833"}

def _feature_from_dem(src,crop):
    top,bottom,left,right=crop
    z=np.ascontiguousarray(src[top:bottom,left:right],dtype=np.float32)
    if z.shape[0]<150 or z.shape[1]<150:
        raise ValueError("Insufficient DEM crop")
    # Height bands in ORIGINAL metres (1m DEM spacing).
    fine=cv2.GaussianBlur(z,(0,0),sigmaX=2.5,sigmaY=2.5)
    mid=cv2.GaussianBlur(z,(0,0),sigmaX=16,sigmaY=16)
    broad=cv2.GaussianBlur(z,(0,0),sigmaX=66,sigmaY=66)
    # Real relief at ~5m-130m scales; no synthetic noise.
    residual=(fine-mid)*0.44+(mid-broad)*0.80
    return np.asarray(residual,dtype=np.float32)

def _placement(h,stamp,source,step):
    n=h.shape[0]
    cx,cy=stamp["center"];rx,ry=stamp["radii"]
    r=max(rx,ry)*1.3
    x0=max(0,int((cx-r)/step));x1=min(n,int((cx+r)/step)+1)
    y0=max(0,int((cy-r)/step));y1=min(n,int((cy+r)/step)+1)
    rows=y1-y0;cols=x1-x0
    if rows<3 or cols<3:return np.zeros_like(h)
    # Input real crop -> world footprint, with an authored rotation.
    feature=_feature_from_dem(source,stamp["crop"])
    tx=np.arange(x0,x1,dtype=np.float32)*step-cx
    ty=np.arange(y0,y1,dtype=np.float32)*step-cy
    XX,YY=np.meshgrid(tx,ty)
    angle=np.deg2rad(stamp["rotation_deg"])
    u=(XX*np.cos(angle)+YY*np.sin(angle))/rx
    v=(-XX*np.sin(angle)+YY*np.cos(angle))/ry
    rho=np.hypot(u,v)
    alpha=np.asarray(base.smoothstep((1.14-rho)/.42),np.float32)
    # sample authentic cropped terrain, never synthesize shape between samples
    mapx=np.ascontiguousarray((u*.46+.5)*(feature.shape[1]-1),np.float32)
    mapy=np.ascontiguousarray((v*.46+.5)*(feature.shape[0]-1),np.float32)
    signal=cv2.remap(feature,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    signal=np.clip(signal,-stamp["cap_m"],stamp["cap_m"])
    delta=np.zeros_like(h)
    delta[y0:y1,x0:x1]=signal*alpha*stamp["strength"]
    return delta

def _bi_sample(a,x,y):
    x=max(0,min(a.shape[1]-1.001,float(x)));y=max(0,min(a.shape[0]-1.001,float(y)))
    ix=int(x);iy=int(y);fx=x-ix;fy=y-iy
    return float(a[iy,ix]*(1-fx)*(1-fy)+a[iy,ix+1]*fx*(1-fy)
         +a[iy+1,ix]*(1-fx)*fy+a[iy+1,ix+1]*fx*fy)

def downhill_incisions(z,land):
    n=z.shape[0];step=EXTENT_M/(n-1)
    # Smooth only to estimate hydraulic direction; NOT to replace terrain.
    sm=cv2.GaussianBlur(z,(0,0),sigmaX=9.0,sigmaY=9.0)
    dy,dx=np.gradient(sm,step,step)
    traces=np.zeros((n,n),np.uint8)
    paths=[]
    for x0,y0 in HEADWATERS_M:
        p=[(int(x0/step),int(y0/step))]
        x=float(x0/step);y=float(y0/step)
        prev=None
        for it in range(430):
            if not (4<x<n-5 and 4<y<n-5):break
            ix=int(x);iy=int(y)
            if not land[iy,ix] or z[iy,ix]<14:break
            vx=-_bi_sample(dx,x,y);vy=-_bi_sample(dy,x,y)
            magnitude=math.hypot(vx,vy)
            if magnitude<0.12:break
            ux=vx/magnitude;uy=vy/magnitude
            if prev is not None:
                # Natural inertia prevents abrupt stair-step marching,
                # while flow always follows the downhill gradient.
                ux=.85*ux+.15*prev[0]
                uy=.85*uy+.15*prev[1]
                mag=math.hypot(ux,uy)
                ux/=mag;uy/=mag
            x+=ux*5.8/step;y+=uy*5.8/step
            prev=(ux,uy)
            point=(int(x),int(y))
            if not p or point!=p[-1]:p.append(point)
        if len(p)<12:continue
        poly=np.asarray(p,np.int32)
        cv2.polylines(traces,[poly],False,255,2,cv2.LINE_AA)
        paths.append({"start_m":[x0,y0],"steps":len(p),"end_m":[round(x*step,1),round(y*step,1)]})
    # Single compound drainage network, distance to nearest streamline.
    d=cv2.distanceTransform(255-traces,cv2.DIST_L2,5)*step
    slope=np.hypot(dx,dy)
    # Narrow process-based incisions - no random hills.
    channel_depth=(5.5*np.exp(-.5*(d/15)**2)+2.6*np.exp(-.5*(d/35)**2))
    factor=np.clip((slope-.12)/.35,0,1)
    cut=channel_depth*factor*land
    return np.asarray(cut,np.float32),paths,traces

def refine(baseline,sources):
    if baseline.shape!=(N,N):raise ValueError("Expected 2033^2 v002 Float32 heightfield")
    step=STEP
    old=baseline.astype(np.float32,copy=False)
    land=old>0
    # Shoreline protection prevents entire coastal outline or sea bathymetry moving.
    shore_dist=distance_transform_edt(land).astype(np.float32)*step
    coastal_guard=base.smoothstep((shore_dist-10)/45).astype(np.float32)
    # Respect original POI heights, including a narrow buildable waterfront.
    yy,xx=np.ogrid[:N,:N]
    anchor_guard=np.ones_like(old,dtype=np.float32)
    for name in ("harbor_waterfront","lower_town","hillside_district"):
        x,y=base.ANCHORS[name]
        d=np.hypot(xx*step-x,yy*step-y)
        anchor_guard*=base.smoothstep((d-22)/85).astype(np.float32)
    changes=np.zeros_like(old,dtype=np.float32)
    contributions={}
    for stamp in STAMP_DEFS:
        delta=_placement(old,stamp,sources[stamp["source"]],step)
        # Restrict stronger movements to naturally uneven regions, low-impact
        # but genuine source texture where a natural shelf is being preserved.
        guarded=delta*coastal_guard*anchor_guard*land
        changes+=guarded
        contributions[stamp["id"]]={"source":stamp["source"],"crop":stamp["crop"],
          "peak_abs_edit_m":round(float(np.max(np.abs(guarded))),2),
          "cells_modified":int(np.count_nonzero(np.abs(guarded)>.25))}
    gully,paths,traces=downhill_incisions(old,land)
    gully*=coastal_guard*anchor_guard
    result=np.where(land,old+changes-gully,old).astype(np.float32)
    # Cannot create new below-sea land or ocean and keep v002 coastline exact.
    result[land]=np.maximum(result[land],.25)
    if not np.isfinite(result).all():raise ValueError("Nonfinite terrain")
    assert np.array_equal(result>0,land)
    return result,{"dem_contributions":contributions,"drainage_paths":paths,
      "drainage_path_count":len(paths),
      "max_dem_delta_m":round(float(np.max(np.abs(changes))),2),
      "max_gully_depth_m":round(float(np.max(gully)),2),
      "coastline_identical":True},traces

def compare(old,new):
    delta=new-old
    land=old>0
    change=np.abs(delta)
    # Lowpass preservation of macro geography (100m scale smoothing).
    macro=cv2.GaussianBlur(delta,(0,0),sigmaX=50.8,sigmaY=50.8)
    metrics={
      "exact_water_mask_preserved":bool(np.array_equal(old>0,new>0)),
      "max_abs_elevation_change_m":round(float(change.max()),2),
      "p95_abs_land_change_m":round(float(np.percentile(change[land],95)),2),
      "macro_change_p99_abs_m":round(float(np.percentile(np.abs(macro),99)),2),
      "changed_land_above_1m_fraction":round(float((change[land]>1).mean()),4),
      "land_area_fraction":round(float(land.mean()),5)}
    anchors={}
    for name,(x,y) in base.ANCHORS.items():
        iy=int(round(y/STEP));ix=int(round(x/STEP))
        anchors[name]=[round(float(old[iy,ix]),2),round(float(new[iy,ix]),2)]
    metrics["anchor_heights_before_after_m"]=anchors
    if not metrics["exact_water_mask_preserved"]:
        raise ValueError("Coastline/sea mask changed unexpectedly")
    if metrics["macro_change_p99_abs_m"]>24:
        raise ValueError("Global geomorphology drifted beyond v003 budget")
    if any(abs(after-before)>3 for name,(before,after) in anchors.items()
           if name in ("harbor_waterfront","lower_town","hillside_district")):
        raise ValueError("Protected POI anchor modified too far")
    return metrics

def make_comparison(out,old,new,metrics):
    # Same camera rendering already provided by base.export. Add difference and
    # side-by-side true heightfield maps for critical visual judgment.
    a=cv2.resize(old,(1100,1100),interpolation=cv2.INTER_AREA)
    b=cv2.resize(new,(1100,1100),interpolation=cv2.INTER_AREA)
    rgb1,_=base.surface_color(a,4000/1099)
    rgb2,_=base.surface_color(b,4000/1099)
    panel=Image.new("RGB",(2232,1170),(16,25,31))
    panel.paste(Image.fromarray(rgb1),(10,50))
    panel.paste(Image.fromarray(rgb2),(1122,50))
    draw=ImageDraw.Draw(panel)
    draw.text((20,15),"V002 / APPROVED COMPOSITION BASELINE",fill=(240,232,214))
    draw.text((1132,15),"V003 / REAL-DEM MESO DETAIL",fill=(240,232,214))
    panel.save(out/"00_compare_v002_v003.jpg",quality=88)
    d=np.clip((b-a)/34,-1,1)
    image=np.empty((1100,1100,3),np.uint8)
    magnitude=np.abs(d)
    image[:,:,0]=np.uint8(53+199*np.clip(d,0,1))
    image[:,:,1]=np.uint8(59+120*(1-magnitude))
    image[:,:,2]=np.uint8(53+201*np.clip(-d,0,1))
    Image.fromarray(image).save(out/"06_elevation_delta.png")
    (out/"v003_quality_report.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description="Isolated DEM geological v003 refinement")
    gate=p.add_mutually_exclusive_group(required=True)
    gate.add_argument("--check",action="store_true")
    gate.add_argument("--generate",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    inp=BASELINE/"heightfield_float32.f32"
    if not inp.is_file() or inp.stat().st_size != N*N*4:
        raise ValueError("Missing immutable v002 Float32 reference")
    dem={}
    receipts=[]
    for name in base.FILE_NAMES:
        src,receipt=read_source(name)
        dem[name]=src
        receipts.append(receipt)
    if a.check:
        print(json.dumps({"status":"ready_for_explicit_run","original_v002_sha256":base.digest(inp),
          "dem_sources":receipts,"stamps":[s["id"] for s in STAMP_DEFS],
          "noise_added":False,"generation_started":False},indent=2));return
    if a.output is None or a.output.exists():
        raise ValueError("Choose a fresh, nonexistent --output folder")
    if a.output.resolve().is_relative_to(HERE/"Inputs") or a.output.resolve().is_relative_to(BASELINE):
        raise ValueError("Output overlaps protected source")
    baseline=np.memmap(inp,dtype="<f4",mode="r",shape=(N,N))
    refined,report,traces=refine(baseline,dem)
    metrics=compare(baseline,refined)
    receipts.append({"v002_heightfield_sha256":base.digest(inp)})
    meta={"schema":"terrainforge.center_fjord.v003","base_version":"center_fjord_v002",
      "tile_extent_m":4000,"resolution":2033,"spacing_m":STEP,"provenance":receipts,
      "process":"local DEM bandpass fragments + gradient-following erosion",
      "macro_composition_status":"preserved","coastline_mask":"exact_preserved",
      "changes":report,"validation":metrics,"not_approved_ue_import":True}
    base.export(refined,meta,a.output)
    Image.fromarray(traces).save(a.output/"07_drainage_traces.png")
    make_comparison(a.output,baseline,refined,metrics)
    print(json.dumps({"status":"completed","output":str(a.output),"quality":metrics,
      "provenance":len(receipts),"sha256":base.digest(a.output/"heightfield.r16")},indent=2))

if __name__=="__main__":
    main()
