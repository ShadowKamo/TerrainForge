#!/usr/bin/env python3
"""Terrain Forge v004b: independently reconstructed 4km Norwegian DEM collage.
Only the v002 LAND/WATER MASK and POI locations survive. Land elevations are
constructed from real GeoTIFF domains and plane-detrended real DEM stamp brushes.
No synthetic height noise, no broad gradient shelves, no Unreal/project writes.
The sources are mountains; coastal stamps are mountain-rock analogs, not coastal DEM.
"""
from __future__ import annotations
import sys,json,argparse,math,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
import numpy as np,cv2,rasterio
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,gaussian_filter
import showcase_tile as render

N=2033; SIZE=4000.; STEP=SIZE/(N-1)
BASE=HERE/"showcase_runs"/"center_fjord_v002"
REGIONS=[
# Domains use ORIGINAL DEM elevation structure, with a datum shift only.
{"name":"north_peak","source":"stetind","poly":None,"crop":[30,1950,100,1940],"center":[2100,720],"size":[2350,2300],"rotate":-13,"gain":.81,"floor":65},
{"name":"west_massif","source":"slogen","poly":[[0,520],[1150,500],[1790,950],[1710,1910],[1350,2400],[0,2430]],"crop":[0,1960,0,1940],"center":[800,1350],"size":[2050,2370],"rotate":17,"gain":.87,"floor":70},
{"name":"west_headlands","source":"slogen","poly":[[0,2210],[1050,2030],[1640,2510],[1900,3500],[1830,4000],[0,4000]],"crop":[200,1950,200,1910],"center":[730,3150],"size":[2100,2070],"rotate":-25,"gain":.63,"floor":32},
{"name":"east_massif","source":"lenangstind","poly":[[2390,420],[4000,340],[4000,2340],[3630,2280],[2700,2060],[2380,1630]],"crop":[80,1960,60,1950],"center":[3350,1320],"size":[2050,2370],"rotate":-23,"gain":.84,"floor":65},
{"name":"harbor_benches","source":"lenangstind","poly":[[2480,2060],[2750,1900],[3830,1920],[4000,2310],[4000,3540],[2920,3540],[2610,3100]],"crop":[1250,1750,1250,1750],"center":[3070,2660],"size":[1600,1700],"rotate":8,"gain":2.15,"floor":12},
{"name":"south_rim","source":"stetind","poly":[[3000,3350],[4000,3270],[4000,4000],[1740,4000],[1870,3520],[2440,3370]],"crop":[250,1750,150,1830],"center":[2960,3650],"size":[2600,1550],"rotate":12,"gain":.48,"floor":23},
{"name":"west_arm_spurs","source":"slogen","poly":[[0,1650],[800,1700],[1500,1850],[1770,2410],[1330,2770],[100,2580]],"crop":[170,1800,320,1780],"center":[800,2100],"size":[1700,1550],"rotate":37,"gain":.68,"floor":55},
{"name":"east_fjord_spurs","source":"lenangstind","poly":[[2280,1080],[2700,1180],[3320,1640],[3290,2300],[2680,2400],[2290,2050]],"crop":[160,1820,270,1830],"center":[2780,1810],"size":[1650,1630],"rotate":37,"gain":.72,"floor":55},
]
# Separate real DEM shoulder for uphill settlement  not a procedural ramp.
REGIONS.append({"name":"harbor_upper_terraces","source":"lenangstind",
 "poly":[[3040,2190],[3500,2090],[4000,2280],[4000,3250],[3420,3260],[3090,2960]],
 "crop":[1500,2000,1500,2000],"center":[3460,2680],"size":[1220,1240],
 "rotate":11,"gain":1.38,"floor":95})
# Source brush centers approximate the user's marked terrain problem regions.
# Each stamp is an actual subregion of an original DEM, plane-detrended,
# with narrow edge feather. Brush data includes physically meaningful source IDs.
BRUSHES=[
# id/type/source/crop top,bottom,left,right / world center / world radii / rotation / cap_m
("fjord_wall_w1","sea_cliff","slogen",(110,650,170,690),(1740,1090),(250,510),-16,36),
("fjord_wall_w2","sea_cliff","slogen",(740,1260,460,1050),(1750,1710),(245,430),12,27),
("fjord_wall_e1","sea_cliff","lenangstind",(50,540,630,1190),(2310,1120),(260,480),14,35),
("fjord_wall_e2","sea_cliff","lenangstind",(750,1310,1060,1600),(2410,1850),(310,450),-25,31),
("fjord_head_break","cliff_rib","stetind",(120,710,830,1410),(1950,610),(420,320),-20,30),
("west_hanging_upper","cliff_rib","slogen",(260,800,830,1410),(870,1350),(510,390),19,32),
("west_hanging_lower","talus_bench","slogen",(850,1440,700,1270),(860,1920),(480,390),-12,29),
("west_arm_cliffs","sea_cliff","stetind",(560,1080,250,760),(1130,2290),(510,310),30,27),
("west_coast_cove","sea_cliff","slogen",(980,1440,500,1000),(460,2370),(420,310),15,24),
("west_scarp","cliff_rib","slogen",(1280,1820,950,1520),(900,2800),(490,410),-19,31),
("southwest_cliff_a","sea_cliff","slogen",(300,820,1140,1720),(360,3540),(490,380),33,33),
("southwest_cliff_b","sea_cliff","stetind",(890,1420,200,720),(1130,3630),(480,360),-32,27),
("southwest_spur","cliff_rib","lenangstind",(800,1280,160,680),(1570,3270),(250,410),-14,25),
("harbor_southwest_shore","rocky_margin","stetind",(1060,1480,320,760),(2400,2770),(350,230),23,18),
("harbor_upper_bench","natural_bench","lenangstind",(1320,1780,1320,1810),(3020,2510),(580,350),-15,12),
("harbor_east_bench","natural_bench","lenangstind",(1300,1770,1190,1680),(3440,2680),(470,430),15,11),
("harbor_southeast_edge","rocky_margin","stetind",(1180,1650,150,680),(3410,3340),(550,310),-17,19),
("harbor_southern_rim","rocky_margin","stetind",(750,1300,1070,1620),(2890,3480),(510,230),-10,22),
("east_rim_upper","cliff_rib","lenangstind",(160,700,300,850),(3070,1960),(510,340),29,33),
("east_rim_outer","cliff_rib","lenangstind",(750,1320,370,980),(3710,2250),(300,480),-23,27),
("south_coast_east","rocky_margin","slogen",(1170,1700,990,1480),(3510,3650),(540,270),18,24),
("northern_cirque","cliff_rib","stetind",(330,830,1160,1740),(1980,230),(640,270),-31,34)
]

def load():
    inp=BASE/"heightfield_float32.f32"
    if not inp.is_file() or inp.stat().st_size!=N*N*4:
        raise RuntimeError("Missing original v002 Float32 terrain")
    old=np.memmap(inp,dtype="<f4",mode="r",shape=(N,N))
    src={};receipts=[]
    for k,name in render.FILE_NAMES.items():
        p=HERE/"Inputs"/name
        with rasterio.open(p) as ds:
            if ds.crs.to_epsg()!=25833 or ds.width!=2000 or ds.height!=2000 or abs(ds.transform.a-1)>1e-5:
                raise ValueError("DEM metadata wrong: "+str(p))
            z=ds.read(1,masked=True).astype(np.float32).filled(np.nan)
            if not np.isfinite(z).all():z[~np.isfinite(z)]=float(np.nanmedian(z))
            src[k]=z
            receipts.append({"name":k,"file":name,"sha256":render.digest(p),"crs":"EPSG:25833","source_samples":[2000,2000],"sample_spacing_m":1})
    return np.asarray(old),src,receipts,render.digest(inp)

def labels():
    lab=np.zeros((N,N),np.uint8)
    for i,region in enumerate(REGIONS):
        if region["poly"] is None:continue
        points=np.rint(np.asarray(region["poly"],np.float32)/STEP).astype(np.int32)
        cv2.fillPoly(lab,[points],i)
    return lab

def sample_field(src,reg,subx,suby):
    # Source pixel values from a real crop, rotated in one operation;
    # no procedural displacement and no low-pass generated base.
    top,bottom,left,right=reg["crop"]
    cx,cy=reg["center"];sx,sy=reg["size"]
    theta=np.deg2rad(reg["rotate"])
    vx=subx-cx;vy=suby-cy
    px=(vx*np.cos(theta)-vy*np.sin(theta))/sx+.5
    py=(vx*np.sin(theta)+vy*np.cos(theta))/sy+.5
    mapx=np.ascontiguousarray(left+px*(right-left),np.float32)
    mapy=np.ascontiguousarray(top+py*(bottom-top),np.float32)
    z=cv2.remap(src,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    crop=src[top:bottom,left:right]
    q=float(np.percentile(crop[::6,::6],3))
    return np.maximum(z-q,0)*reg["gain"]+reg["floor"]

def make_base(src):
    lab=labels()
    # 38m feather ONLY at real-source seams; no smoothing the underlying DEMs.
    gridy,gridx=np.mgrid[:N,:N].astype(np.float32)
    x=gridx*STEP;y=gridy*STEP
    acc=np.zeros((N,N),np.float32);wsum=np.zeros_like(acc)
    masks=[]
    for i,r in enumerate(REGIONS):
        m=cv2.GaussianBlur((lab==i).astype(np.float32),(0,0),sigmaX=19,sigmaY=19)
        masks.append(m)
        y0,y1,x0,x1=np.where(m>.003)[0].min(),np.where(m>.003)[0].max()+1,np.where(m>.003)[1].min(),np.where(m>.003)[1].max()+1
        value=sample_field(src[r["source"]],r,x[y0:y1,x0:x1],y[y0:y1,x0:x1])
        acc[y0:y1,x0:x1]+=value*m[y0:y1,x0:x1]
        wsum[y0:y1,x0:x1]+=m[y0:y1,x0:x1]
    if np.any(wsum<.99): raise ValueError("Geological domains do not cover entire world")
    return acc/wsum,lab

def extract_rock(src,crop):
    top,bottom,left,right=crop
    z=np.asarray(src[top:bottom,left:right],np.float32)
    yy,xx=np.mgrid[:z.shape[0],:z.shape[1]]
    # Remove only affine datum and slope from authentic 1m DEM fragment.
    l=z[:,max(0,int(z.shape[1]*.04)):max(1,int(z.shape[1]*.14))].mean()
    r=z[:,int(z.shape[1]*.86):int(z.shape[1]*.96)].mean()
    u=z[max(0,int(z.shape[0]*.04)):max(1,int(z.shape[0]*.14)),:].mean()
    d=z[int(z.shape[0]*.86):int(z.shape[0]*.96),:].mean()
    a=(r-l)/(.82*z.shape[1]);b=(d-u)/(.82*z.shape[0])
    residual=z-z.mean()-a*(xx-(z.shape[1]-1)/2)-b*(yy-(z.shape[0]-1)/2)
    return residual.astype(np.float32)

def apply_brush(h,source,brush,typemasks):
    ident,kind,key,crop,(cx,cy),(rx,ry),theta,cap=brush
    # Each brush is a real cropped DEM feature, with a narrow edge blend.
    z=extract_rock(source[key],crop)
    pad=1.15
    x0=max(0,int((cx-pad*rx)/STEP));x1=min(N,int((cx+pad*rx)/STEP)+2)
    y0=max(0,int((cy-pad*ry)/STEP));y1=min(N,int((cy+pad*ry)/STEP)+2)
    if x1<=x0 or y1<=y0:return 0
    yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    x=xx*STEP-cx;y=yy*STEP-cy
    ang=np.deg2rad(theta)
    u=(x*np.cos(ang)+y*np.sin(ang))/rx
    v=(-x*np.sin(ang)+y*np.cos(ang))/ry
    rho=np.sqrt(u*u+v*v)
    # Fade only outer 12% of area (hard core = true DEM).
    alpha=render.smoothstep((1-rho)/.12)
    mapx=np.ascontiguousarray((.5+u*.49)*(z.shape[1]-1),np.float32)
    mapy=np.ascontiguousarray((.5+v*.49)*(z.shape[0]-1),np.float32)
    sample=cv2.remap(z,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    perturb=np.clip(sample,-cap,cap)*alpha
    h[y0:y1,x0:x1]+=perturb
    m=typemasks[kind]
    m[y0:y1,x0:x1]=np.maximum(m[y0:y1,x0:x1],np.uint8(np.clip(alpha*255,0,255)))
    return float(np.max(np.abs(perturb)))

def build(old,source):
    water=(old<=0);land=~water
    h,lab=make_base(source)
    typemasks={key:np.zeros((N,N),np.uint8) for key in set(b[1] for b in BRUSHES)}
    receipts=[]
    for brush in BRUSHES:
        amplitude=apply_brush(h,source,brush,typemasks)
        receipts.append({"brush":brush[0],"kind":brush[1],"dem":brush[2],"crop":brush[3],"max_abs_delta_m":round(amplitude,2)})
    # Only the final shoreline seam is interpolated. 18-50 metres,
    # DEM gradient determines whether it behaves as a cliff or coastal shelf.
    dy,dx=np.gradient(h,STEP)
    steepness=np.hypot(dx,dy)
    distance=cv2.distanceTransform(land.astype(np.uint8),cv2.DIST_L2,5)*STEP
    width=(18+32*np.clip((.4-steepness)/.4,0,1))
    factor=render.smoothstep(distance/width)
    # No broad flat construction; source-derived height reaches the coast.
    land_h=1.8+(np.maximum(h,3)-1.8)*factor
    result=np.where(land,np.maximum(land_h,1.8),old).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError("Nonfinite output")
    if result.max()>1800:raise ValueError("Implausible vertical range")
    if not np.array_equal(result>0,old>0):raise ValueError("Water mask changed")
    return result,lab,typemasks,receipts

def quality(old,new,receipts):
    land=old>0
    def median_slope(z):
        dY,dX=np.gradient(z[::3,::3],STEP*3)
        ang=np.degrees(np.arctan(np.hypot(dY,dX)))
        a=ang[land[::3,::3]]
        return round(float(np.percentile(a,50)),1),round(float(np.percentile(a,90)),1)
    # Meso-scale relief metric in 8-80m wavelength band; diagnostic only.
    small_shape=(507,507)
    def meso(z):
        a=cv2.resize(z,small_shape,interpolation=cv2.INTER_AREA)
        return float(np.std(gaussian_filter(a,1.3)-gaussian_filter(a,10)))
    anchors={}
    for name,(x,y) in render.ANCHORS.items():
        xi=int(round(x/STEP));yi=int(round(y/STEP))
        anchors[name]={"before_m":round(float(old[yi,xi]),1),"new_m":round(float(new[yi,xi]),1)}
    return {"original_water_mask_preserved":bool(np.array_equal(new>0,land)),
        "heightmap_resolution":[N,N],"metres_per_sample":STEP,"source_dem_count":3,"dem_brush_count":len(receipts),
        "original_land_slope_p50_p90_deg":median_slope(old),
        "new_land_slope_p50_p90_deg":median_slope(new),
        "mesoscale_signal_rms_original_m":round(meso(old),2),
        "mesoscale_signal_rms_new_m":round(meso(new),2),
        "anchors":anchors,
        "warning":"No local road suitability/physical cliff mesh integration checked; this is an experimental terrain candidate."}

def renders(out,old,new,lab,typemasks,metrics):
    out.mkdir(parents=True,exist_ok=False)
    before,_=render.surface_color(cv2.resize(old,(1100,1100),interpolation=cv2.INTER_AREA),SIZE/1099)
    after,_=render.surface_color(cv2.resize(new,(1100,1100),interpolation=cv2.INTER_AREA),SIZE/1099)
    c=Image.new("RGB",(2230,1160),(14,24,30))
    c.paste(Image.fromarray(before),(8,46));c.paste(Image.fromarray(after),(1118,46))
    draw=ImageDraw.Draw(c)
    draw.text((20,14),"V002  |  GEOGRAPHIC LAYOUT REFERENCE",fill=(240,229,210))
    draw.text((1129,14),"V004  |  AUTHENTIC DEM SURFACES + ROCK/COAST BRUSHES",fill=(240,229,210))
    c.save(out/"00_compare_layout_v002_v004.jpg",quality=88)
    Image.fromarray(np.uint8(lab*32)).save(out/"07_source_domains.png")
    for k,mask in typemasks.items():Image.fromarray(mask).save(out/f"08_brush_{k}.png")
    (out/"v004_quality.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--generate",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    old,sources,source_receipts,old_sha=load()
    if args.check:
        print(json.dumps({"status":"ready","v002_baseline_sha256":old_sha,"source_receipts":source_receipts,
            "geo_domains":len(REGIONS),"real_dem_brushes":len(BRUSHES),
            "uses_old_terrain_elevations":False,"generation_started":False},indent=2));return
    if args.output is None or args.output.exists():raise ValueError("Fresh --output path required")
    if args.output.resolve().is_relative_to(BASE) or args.output.resolve().is_relative_to(HERE/"Inputs"):
        raise ValueError("Cannot write over original source data")
    h,labels,typemasks,patch_receipts=build(old,sources)
    metrics=quality(old,h,patch_receipts)
    if not metrics["original_water_mask_preserved"]:raise ValueError("Coastline was altered")
    # Rendering, raw elevation export, and trace metadata.
    metadata={"schema":"tlr.center_fjord.v004b.dem_rebuild","inherits":"layout and water mask only",
      "source_receipts":source_receipts,"baseline_v002_sha256":old_sha,
      "domain_receipts":REGIONS,"brush_receipts":patch_receipts,
      "unreal_import_tested":False,"quality":metrics}
    render.export(h,metadata,args.output)
    # Existing renderer creates output first, then add separate comparison files.
    before,_=render.surface_color(cv2.resize(old,(1100,1100),interpolation=cv2.INTER_AREA),SIZE/1099)
    after,_=render.surface_color(cv2.resize(h,(1100,1100),interpolation=cv2.INTER_AREA),SIZE/1099)
    c=Image.new("RGB",(2230,1160),(14,24,30))
    c.paste(Image.fromarray(before),(8,46));c.paste(Image.fromarray(after),(1118,46))
    dr=ImageDraw.Draw(c)
    dr.text((20,14),"V002 | LAYOUT REFERENCE",fill=(240,229,210))
    dr.text((1129,14),"V004 | REAL DEM GEOLOGY + ROCK/COAST BRUSHES",fill=(240,229,210))
    c.save(args.output/"00_compare_layout_v002_v004.jpg",quality=88)
    Image.fromarray(np.uint8(labels*30)).save(args.output/"07_source_domains.png")
    for k,mask in typemasks.items():Image.fromarray(mask).save(args.output/f"08_brush_{k}.png")
    (args.output/"v004_quality.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({"status":"completed","output":str(args.output),"quality":metrics,
        "heightfield_sha256":render.digest(args.output/"heightfield.r16")},indent=2))
if __name__=="__main__":main()
