#!/usr/bin/env python3
"""TLR Terrain Forge v0.1: isolated four-world terrain prototype.

Never starts world generation on import or --check. No Unreal bridge.
Historical HeightMap sources and old 64 km levels remain immutable.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "world_recipes.json"
REF_PATTERN = "TLR_FixedArchipelago_v03_x{x}_y{y}.r16"

def file_hash(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def load_config(p=CONFIG):
    c = json.loads(Path(p).read_text(encoding="utf-8"))
    if c.get("schema")!=1 or c.get("world_extent_m")!=16000:
        raise ValueError("Only schema 1, 16km worlds are supported")
    if set(c.get("worlds",{})) != {"A","B","C","D"}:
        raise ValueError("Four configured world variants A-D required")
    if len({v["seed"] for v in c["worlds"].values()})!=4:
        raise ValueError("Every world needs a distinct fixed seed")
    return c

def resolve_sources(c, inp):
    inp = Path(inp)
    sources = {}
    for name, glob in c["source_dem_catalog"].items():
        matches = sorted(p for p in inp.glob(glob) if p.is_file()) if inp.is_dir() else []
        if matches: sources[name] = matches[0]
    return sources

def real_dem(path):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        if not src.crs or src.count < 1:
            raise ValueError("Source DEM lacks projection: "+str(path))
        data = src.read(1, masked=True, out_shape=(min(513,src.height),min(513,src.width)),resampling=Resampling.bilinear)
        arr = np.asarray(data.astype(np.float32).filled(np.nan),dtype=np.float32)
        if np.isfinite(arr).sum() < .7*arr.size:
            raise ValueError("Too many missing DEM samples: "+str(path))
        q = float(np.nanpercentile(arr,5))
        arr[~np.isfinite(arr)] = q
        relief = np.maximum(arr-q,0)
        receipt={"path":str(path),"sha256":file_hash(path),"crs":str(src.crs),
                 "input_shape":[src.height,src.width],"pixel_spacing":[abs(src.transform.a),abs(src.transform.e)],
                 "baseline_m":q}
        return relief,receipt

def noise(rng,n,k):
    field=cv2.resize(rng.standard_normal((k,k)).astype(np.float32),(n,n),interpolation=cv2.INTER_CUBIC)
    return field/max(.1,float(field.std()))

def heritage_land(ref,n):
    small=np.empty((1009,1009),dtype=np.uint8)
    for ty in range(3):
        for tx in range(3):
            p=ref/REF_PATTERN.format(x=tx,y=ty)
            if not p.is_file() or p.stat().st_size!=4033*4033*2:
                raise FileNotFoundError("Missing immutable heritage tile: "+str(p))
            t=np.memmap(p,mode="r",dtype="<u2",shape=(4033,4033))
            small[ty*336:ty*336+337,tx*336:tx*336+337]=(t[::12,::12]>32768)
    return cv2.resize(small,(n,n),interpolation=cv2.INTER_NEAREST)

def landmask(w,n,ref,rng,step):
    if w["coastline_mode"]=="historical_9tile_landmask":
        binary=heritage_land(ref,n)
    elif w["coastline_mode"]=="polygons":
        binary=np.zeros((n,n),dtype=np.uint8)
        for poly in w["polygons"]:
            pts=np.rint(np.asarray(poly,dtype=np.float32)*(n-1)).astype(np.int32)
            cv2.fillPoly(binary,[pts],1)
    else: raise ValueError("Unknown coastline mode")
    sd=(cv2.distanceTransform(binary,cv2.DIST_L2,5)-
        cv2.distanceTransform(1-binary,cv2.DIST_L2,5))*step
    waviness=.6*noise(rng,n,24)+.24*noise(rng,n,72)
    land=(sd+w["coast_jag_m"]*waviness>0).astype(np.uint8)
    for area in w.get("protected_water_zones",[]):
        cx,cy=area["center"]
        yy,xx=np.ogrid[:n,:n]
        d2=((xx/(n-1)-cx)*16000)**2+((yy/(n-1)-cy)*16000)**2
        land[d2 < area["radius_m"]**2]=0
    return land

def path_distance(n,pts,step):
    m=np.ones((n,n),dtype=np.uint8)
    p=np.rint(np.asarray(pts,dtype=np.float32)*(n-1)).astype(np.int32)
    cv2.polylines(m,[p],False,0,2)
    return cv2.distanceTransform(m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*step

def transplant(h,land,relief,site,step):
    n=h.shape[0]
    cx,cy=[int(v*(n-1)) for v in site["center"]]
    radius=float(site["radius_m"])
    pad=max(10,int(1.35*radius/step))
    x0,x1=max(0,cx-pad),min(n,cx+pad+1)
    y0,y1=max(0,cy-pad),min(n,cy+pad+1)
    w,hh=x1-x0,y1-y0
    if w==0 or hh==0:return
    target=cv2.resize(relief,(w,hh),interpolation=cv2.INTER_CUBIC)
    mat=cv2.getRotationMatrix2D(((w-1)/2,(hh-1)/2),site.get("turn_deg",0),1)
    target=cv2.warpAffine(target,mat,(w,hh),borderMode=cv2.BORDER_REFLECT_101)
    xs=(np.arange(x0,x1,dtype=np.float32)-cx)*step/radius
    ys=(np.arange(y0,y1,dtype=np.float32)-cy)*step/radius
    dist=np.sqrt(xs[None,:]**2+ys[:,None]**2)
    blend=np.clip((1.28-dist)/.75,0,1)
    blend=blend*blend*(3-2*blend)*site["strength"]*land[y0:y1,x0:x1]
    patch=h[y0:y1,x0:x1]
    endpoint=np.maximum(patch,45+target*site["gain"])
    patch[:]=(1-blend)*patch+blend*endpoint

def generate(w,n,loaded,reference):
    if n<65 or (n-1)%8:
        raise ValueError("N>=65 and (N-1) divisible by eight required")
    step=16000/(n-1)
    rng=np.random.default_rng(int(w["seed"]))
    land=landmask(w,n,reference,rng,step)
    inside=cv2.distanceTransform(land,cv2.DIST_L2,5)*step
    outside=cv2.distanceTransform(1-land,cv2.DIST_L2,5)*step
    a=noise(rng,n,35)
    b=noise(rng,n,125)
    fine=noise(rng,n,max(130,n//7))
    base=(3+34*(1-np.exp(-inside/145))+65*(1-np.exp(-inside/900))).astype(np.float32)
    base+=(19*a+7*b)*np.clip(inside/500,0,1)
    ridge=np.zeros_like(base)
    for x0,y0,x1,y1,elev,width in w["ridges"]:
        d=path_distance(n,[(x0,y0),(x1,y1)],step)
        ridge=np.maximum(ridge,(elev*np.exp(-.5*(d/width)**1.65)).astype(np.float32))
    base+=ridge*np.clip(inside/230,0,1)
    base+=12*fine*np.clip((base-160)/1400,0,1)
    for x0,y0,x1,y1,width in w.get("valleys",[]):
        d=path_distance(n,[(x0,y0),(x1,y1)],step)
        t=(.65*np.exp(-.5*(d/width)**2)).astype(np.float32)
        base=(1-t)*base+t*np.minimum(base,75)
    used=[]
    for site in w["dem_sites"]:
        if site["source"] not in loaded:
            raise ValueError("Real DEM required, source missing: "+site["source"])
        arr,receipt=loaded[site["source"]]
        transplant(base,land,arr,site,step)
        used.append(receipt)
    ocean=-3-250*(1-np.exp(-outside/1400))
    h=np.where(land>0,np.maximum(base,2),np.minimum(ocean,-2)).astype(np.float32)
    if not np.isfinite(h).all() or h.max()>2400:
        raise ValueError("Nonfinite or out-of-range terrain")
    return h,{"seed":w["seed"],"source_dem":used,"world_extent_m":[16000,16000],
              "resolution":[n,n],"spacing_m":step,"land_fraction":float(land.mean()),
              "elevation_range_m":[float(h.min()),float(h.max())],
              "poi_anchors":w.get("poi_anchors",[]),"not_approved_ue_import":True}

def masks(h,step):
    dy,dx=np.gradient(h,step,step)
    slope=np.degrees(np.arctan(np.hypot(dx,dy)))
    land=h>0
    return {
     "Rock":(land*np.clip((slope-13)/32,0,1)*255).astype(np.uint8),
     "Coast":(np.clip(np.exp(-abs(h)/27),0,1)*255).astype(np.uint8),
     "Alpine":(land*np.clip((h-650)/900,0,1)*255).astype(np.uint8),
     "Vegetation":(land*np.clip((30-slope)/25,0,1)*np.clip((1500-h)/1200,0,1)*255).astype(np.uint8),
     "Buildable":((land & (slope<10) & (h>5)).astype(np.uint8)*255)}

def preview(h):
    n=min(h.shape[0],1401)
    s=cv2.resize(h,(n,n),interpolation=cv2.INTER_AREA)
    dy,dx=np.gradient(s,16000/(n-1),16000/(n-1))
    shade=np.clip(.76-.26*dx-.19*dy,.30,1.15)[...,None]
    t=np.clip((s-10)/1750,0,1)[...,None]
    rgb=(np.array([77,119,81])*(1-t)+np.array([194,191,169])*t)*shade
    depth=np.clip(-s/250,0,1)[...,None]
    sea=np.array([38,95,112])*(1-depth)+np.array([13,43,65])*depth
    rgb[s<=0]=sea[s<=0]
    return np.clip(rgb,0,255).astype(np.uint8)

def safe_destination(out,sources):
    out=out.resolve()
    if out.exists():raise FileExistsError("Use a fresh versioned output directory")
    for s in sources:
        s=s.resolve()
        if out==s or out in s.parents or s in out.parents:
            raise ValueError("Output overlaps source files or input root")

def export(h,meta,out,tiled=False):
    from PIL import Image
    n=h.shape[0]
    raw_float=np.rint(32768+h*12800/1100)
    if raw_float.min()<0 or raw_float.max()>65535:
        raise ValueError("Would clip R16; export refused")
    raw=raw_float.astype("<u2")
    out.mkdir(parents=True,exist_ok=False)
    (out/"world.r16").write_bytes(raw.tobytes(order="C"))
    Image.fromarray(preview(h)).save(out/"world_preview.png")
    for name,img in masks(h,16000/(n-1)).items():
        Image.fromarray(img).save(out/("Weight_"+name+".png"))
    if tiled:
        span=(n-1)//8
        for ty in range(8):
            for tx in range(8):
                section=raw[ty*span:(ty+1)*span+1,tx*span:(tx+1)*span+1]
                (out/f"World_x{tx}_y{ty}.r16").write_bytes(section.tobytes(order="C"))
    meta.update({"world_raw_sha256":file_hash(out/"world.r16"),
                 "sea_level_raw16":32768,"r16_z_scale":1100,
                 "raster_orientation":"NW origin; X east; Y south",
                 "tile_count":[8,8] if tiled else None,
                 "unreal_import_verified":False})
    (out/"receipt.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser(description="Offline 16km terrain preparation, explicit run gate")
    ap.add_argument("--config",type=Path,default=CONFIG)
    ap.add_argument("--inputs",type=Path,default=HERE/"inputs")
    ap.add_argument("--reference",type=Path,default=HERE.parent/"HeightMap"/"TLR_FixedArchipelago_v03_FULL_9Tile")
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--generate",choices=["A","B","C","D"])
    ap.add_argument("--resolution",type=int,default=4033)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--tiled",action="store_true")
    a=ap.parse_args()
    c=load_config(a.config)
    available=resolve_sources(c,a.inputs)
    if a.check:
        import importlib.util
        required={s["source"] for w in c["worlds"].values() for s in w["dem_sites"]}
        print(json.dumps({
          "four_world_recipes":sorted(c["worlds"]),
          "required_dem":sorted(required),
          "available_dem":sorted(required & set(available)),
          "missing_dem":sorted(required-set(available)),
          "heritage_reference_complete":all((a.reference/REF_PATTERN.format(x=x,y=y)).is_file() for y in range(3) for x in range(3)),
          "dependencies":{x:bool(importlib.util.find_spec(x)) for x in ("numpy","cv2","rasterio","PIL")},
          "generation_started":False},indent=2))
        return
    if a.resolution not in (4033,8129):raise ValueError("Only 4033 or 8129 production resolutions")
    if a.out is None:raise ValueError("Explicit new --out directory required")
    w=c["worlds"][a.generate]
    needed={s["source"] for s in w["dem_sites"]}
    if not needed<=set(available):
        raise ValueError("Missing original real DEM TIFFs: "+", ".join(sorted(needed-set(available))))
    safe_destination(a.out,[a.config,a.inputs,a.reference])
    loaded={k:real_dem(available[k]) for k in needed}
    h,meta=generate(w,a.resolution,loaded,a.reference)
    meta.update({"world_id":a.generate,"world_name":w["name"],
                 "recipe_sha256":file_hash(a.config)})
    export(h,meta,a.out,tiled=a.tiled)
    print(json.dumps({"world_id":a.generate,"heightmap":str(a.out/"world.r16"),
                      "sha256":file_hash(a.out/"world.r16")},indent=2))

if __name__=="__main__":
    main()
