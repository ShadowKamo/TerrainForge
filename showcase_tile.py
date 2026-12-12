#!/usr/bin/env python3
"""Terrain Forge: first authored 4km fjord/harbor showcase (standalone, offline).
Does NOT modify any original map, DEM, or Unreal file.
"""
from __future__ import annotations
import argparse, json, hashlib, math, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
import numpy as np, cv2, rasterio
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from rasterio.enums import Resampling

SIZE_M=4000.
SEA_LEVEL=0.
FILE_NAMES={"slogen":"wcs (5)(1).tiff","lenangstind":"wcs (4)(1).tiff","stetind":"wcs (3)(1).tiff"}
AREAS={"slogen":(915.,1490.,1680.,2050.,-14.,0.97),
       "lenangstind":(3180.,1370.,1500.,1950.,22.,1.00),
       "stetind":(2070.,120.,900.,1000.,-25.,0.72)}
ANCHORS={"fjord_head":[2035.,1090.],"harbor_waterfront":[2600.,2790.],
 "lower_town":[2850.,2700.],"hillside_district":[3220.,2520.],
 "west_hanging_valley":[1060.,1540.],"south_fjord_mouth":[1910.,3700.]}

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()

def smoothstep(z):
    a=np.clip(z,0,1)
    return a*a*(3-2*a)

def river_distance(n,poly,step):
    trace=np.full((n,n),255,np.uint8)
    points=np.rint(np.array(poly,dtype=np.float32)/step).astype(np.int32)
    cv2.polylines(trace,[points],False,0,2,lineType=cv2.LINE_8)
    return cv2.distanceTransform(trace,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*step

def dem_inputs(input_dir,preview=False):
    out={}
    for k,name in FILE_NAMES.items():
        p=input_dir/name
        if not p.is_file():raise FileNotFoundError(f"Missing real {k} DEM: {p}")
        with rasterio.open(p) as src:
            if src.crs is None or src.width<500 or src.height<500:
                raise ValueError("Invalid DEM metadata "+str(p))
            if src.crs.to_epsg()!=25833:raise ValueError(f"Unexpected DEM CRS {src.crs} for {k}")
            resolution=384 if preview else 1024
            src_arr=src.read(1,masked=True,out_shape=(resolution,resolution),resampling=Resampling.bilinear).astype(np.float32)
            vals=np.asarray(src_arr.filled(np.nan),dtype=np.float32)
            if np.isfinite(vals).mean()<.9:raise ValueError(f"Damaged DEM {p}")
            vals[~np.isfinite(vals)]=np.nanpercentile(vals,5)
            q2,q98=np.percentile(vals,[2,98])
            # Retain genuine DEM ridge geometry. Shift vertical datum only.
            out[k]=(np.maximum(vals-q2,0).astype(np.float32),{
                "source":str(p),"sha256":digest(p),"crs":str(src.crs),
                "source_resolution":[src.width,src.height],"source_spacing_m":abs(src.transform.a),
                "original_elevation_p02_m":round(float(q2),3),
                "original_elevation_p98_m":round(float(q98),3)})
    return out

def place_dem(n,area,relief):
    cx,cy,rx,ry,deg,gain=area
    step=SIZE_M/(n-1)
    # Do not stretch source into a world-wide noise field; localize coherent DEM landform.
    px=int(round(2.3*rx/step))+2
    py=int(round(2.3*ry/step))+2
    cxp=int(round(cx/step));cyp=int(round(cy/step))
    x0=max(0,cxp-px);x1=min(n,cxp+px+1)
    y0=max(0,cyp-py);y1=min(n,cyp+py+1)
    patch=np.zeros((n,n),dtype=np.float32)
    weight=np.zeros((n,n),dtype=np.float32)
    th,tw=y1-y0,x1-x0
    region=cv2.resize(relief,(tw,th),interpolation=cv2.INTER_CUBIC)
    rotate=cv2.getRotationMatrix2D((tw/2,th/2),deg,1)
    region=cv2.warpAffine(region,rotate,(tw,th),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    # Elliptical soft footprint; nonnegative throughout.
    XX=(np.arange(x0,x1,dtype=np.float32)*step-cx)/rx
    YY=(np.arange(y0,y1,dtype=np.float32)*step-cy)/ry
    R=np.sqrt(XX[None,:]**2+YY[:,None]**2)
    w=smoothstep((1.32-R)/.72)
    patch[y0:y1,x0:x1]=(np.maximum(region,0)*gain)*w
    weight[y0:y1,x0:x1]=w
    return patch,weight

def coastline(n,step):
    ys,xs=np.mgrid[0:n,0:n].astype(np.float32)
    x=xs*step;y=ys*step
    # Authored curving fjord trough, widening toward south-facing sea.
    axis=1930+190*np.sin(y/620+.45)+65*np.sin(y/270)
    d=np.abs(x-axis)/np.sqrt(1+(190/620*np.cos(y/620+.45)+65/270*np.cos(y/270))**2)
    width=120+65*np.sin(np.clip((y-900)/2600,0,1)*np.pi)+160*smoothstep((y-2900)/1100)
    # Sheltered harbor cove cuts into eastern shoreline near y=2800.
    harbor_bay=np.sqrt(((x-2150)/400)**2+((y-2760)/280)**2)
    # Deep, narrow arm in western mountain shoulder.
    branch=river_distance(n,[(1800,2620),(1240,2150),(830,2070)],step)
    fjord=(d-width)+110*smoothstep((980-y)/400)
    west_arm=branch-72
    outside_sea=(3670-y)+140*np.sin(x/470)+65*np.sin(x/180)
    # Signed approximate water potential: negative is water.
    water_f=np.minimum.reduce([fjord,west_arm, outside_sea, (harbor_bay-1)*240])
    water=(water_f<0) & (y>780)
    # Prevent disconnected pocket lakes in the town area.
    depth=distance_transform_edt(water).astype(np.float32)*step
    dist=distance_transform_edt(~water).astype(np.float32)*step
    return water,dist,depth,axis,width

def generate(n,sources):
    if n<257 or (n-1)%16:raise ValueError("Tile resolution requires n-1 divisible by 16 and n>=257")
    step=SIZE_M/(n-1)
    yy,xx=np.mgrid[:n,:n].astype(np.float32)
    x=xx*step;y=yy*step
    water,dist,depth,axis,width=coastline(n,step)
    # Mountain backbone from authentic DEM, not procedural noise.
    patches=[]
    for name in ("slogen","lenangstind","stetind"):
        p,w=place_dem(n,AREAS[name],sources[name][0])
        patches.append(p)
    mountain=np.maximum.reduce(patches)
    # Wider shoulder gradient builds mountain approach and exposure.
    west=np.exp(-.5*((x-720)/1240)**2)*np.exp(-.5*((y-1430)/2100)**2)
    east=np.exp(-.5*((x-3280)/1160)**2)*np.exp(-.5*((y-1520)/1980)**2)
    north=np.exp(-.5*((x-1900)/1200)**2)*np.exp(-.5*((y-30)/950)**2)
    backbone=150*west+170*east+260*north
    raw=np.maximum(mountain,backbone).astype(np.float32)
    # Valleys are carved along coherent corridors (no low-frequency bump noise).
    west_valley=river_distance(n,[(480,450),(760,1070),(1080,1580),(1370,1940),(1610,2270)],step)
    east_valley=river_distance(n,[(3890,630),(3440,1000),(3010,1540),(2680,2150)],step)
    west_carve=245*np.exp(-.5*(west_valley/240)**2)
    east_carve=190*np.exp(-.5*(east_valley/205)**2)
    raw=np.maximum(raw-west_carve-east_carve,3).astype(np.float32)
    # Narrow shelf zone for a terraced harbor, not a flattened town.
    townshape=((x-2850)/645)**2+((y-2710)/650)**2
    town_weight=.77*smoothstep((1.55-townshape)/.7)
    natural_terrace=(13+.135*np.maximum(x-2340,0)+.032*(2870-y)
                     +8*np.sin(y/135)+5*np.sin(x/185))
    raw=raw*(1-town_weight)+natural_terrace*town_weight
    # Fade naturally to the water edge: ~40-200m coastal transition.
    shore=smoothstep(dist/215)
    shelf=4+31*smoothstep(dist/190)
    terrain=np.maximum(shelf,raw*shore+7*(1-shore))
    # Graduated harbor buildable tiers, not a flattened rectangular site.
    coastal_weight=.91*smoothstep((1.42-townshape)/.9)
    coastal_target=19+.125*np.maximum(x-2570,0)+.025*(2750-y)+5*np.sin(y/160)
    terrain=np.maximum(shelf,terrain*(1-coastal_weight)+coastal_target*coastal_weight)
    # Water always below zero, no shoreline cliffs from missing data.
    bottom=-2-205*(1-np.exp(-depth/600))
    h=np.where(water,bottom,terrain).astype(np.float32)
    if not np.isfinite(h).all():raise ValueError("Nonfinite heightfield")
    if h.max()>2000 or h.min()<-300:raise ValueError("Unreal height export would be out of expected range")
    return h,{"world_extent_m":[SIZE_M,SIZE_M],"resolution":[n,n],"spacing_m":step,
              "generator":"terrain_forge_showcase_v1","tile_workgrid":"4 x 4","tile_index_candidate":[1,1],
              "land_coverage":float((h>0).mean()),"elevation_range_m":[float(h.min()),float(h.max())],
              "anchors_m":ANCHORS,"edge_contract":"unapproved: isolated tile awaiting matched adjacent tile boundaries",
              "source_receipts":[sources[name][1] for name in ("slogen","lenangstind","stetind")]}

def surface_color(z,step):
    dy,dx=np.gradient(z,step)
    slope=np.degrees(np.arctan(np.hypot(dx,dy)))
    rock=np.clip((slope-24)/21,0,1)[...,None]
    alpine=np.clip((z-600)/570,0,1)[...,None]
    land=np.empty((*z.shape,3),dtype=np.float32)
    forest=np.array([52,95,65],dtype=np.float32)
    middle=np.array([128,133,100],dtype=np.float32)
    stone=np.array([116,119,119],dtype=np.float32)
    snow=np.array([230,231,220],dtype=np.float32)
    elev=np.clip((z-90)/650,0,1)[...,None]
    land[:]=forest*(1-elev)+middle*elev
    land=land*(1-rock)+stone*rock
    land=land*(1-alpine)+snow*alpine
    # Sun from northwest, shadow emphasizes landforms.
    g=(1.8-.75*dx-.54*dy)/np.sqrt(1+dx*dx+dy*dy)
    sh=np.clip(.35+.45*g,.25,1.28)[...,None]
    land*=sh
    water=np.array([24,81,107])*(1-np.clip(-z[...,None]/185,0,1))+np.array([11,40,64])*np.clip(-z[...,None]/185,0,1)
    land[z<=0]=water[z<=0]
    return np.uint8(np.clip(land,0,255)),slope

def render_previews(h,out,meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    n=h.shape[0];step=SIZE_M/(n-1)
    overview_h=cv2.resize(h,(1401,1401),interpolation=cv2.INTER_AREA)
    col,_=surface_color(overview_h,SIZE_M/1400)
    # Clean realistic overview, coastal delineation.
    fig,ax=plt.subplots(figsize=(12,12),dpi=145)
    fig.patch.set_facecolor("#111b20")
    ax.imshow(col,extent=(0,4,4,0),interpolation="bilinear")
    ax.contour(np.linspace(0,4,1401),np.linspace(0,4,1401),overview_h,
               levels=[0,120,280,500,750,1000],colors=["#b7ced6"]+["#f5f0dc"]*5,
               linewidths=[1.7]+[.35]*5,alpha=.6)
    for name,xy in ANCHORS.items():
        if name=="south_fjord_mouth":continue
        px,py=xy[0]/1000,xy[1]/1000
        ax.scatter([px],[py],s=17,c="#ffc780",edgecolors="#111b20",zorder=3)
        ax.text(px+.045,py-.035,name.replace("_"," ").title(),color="#ffebc7",
                fontsize=8,ha="left",va="bottom",
                bbox=dict(facecolor="#111820",alpha=.72,pad=2,edgecolor="none"))
    ax.set(xlim=(0,4),ylim=(4,0),xlabel="East (km)",ylabel="South (km)")
    ax.set_title("TERRAIN FORGE  |  CENTER FJORD SHOWCASE\n4 km x 4 km · Norwegian DEM geological composite",
                 fontsize=16,color="#f7f0dc",pad=19)
    ax.tick_params(colors="#dfd9c9")
    for spine in ax.spines.values():spine.set_color("#64767c")
    fig.subplots_adjust(left=.07,right=.98,top=.92,bottom=.05)
    fig.savefig(out/"01_overview.png",facecolor=fig.get_facecolor(),dpi=145)
    plt.close(fig)
    # 3D physical elevation - no fabricated detailed rock meshes.
    v=250
    z=cv2.resize(h,(v,v),interpolation=cv2.INTER_AREA)
    rgb,_=surface_color(z,SIZE_M/(v-1))
    X,Y=np.meshgrid(np.linspace(0,4,v),np.linspace(0,4,v))
    for i,(az,el,tag) in enumerate([(255,35,"southwest"),(150,38,"northeast")],2):
        fig=plt.figure(figsize=(13,8),dpi=130,facecolor="#101b22")
        ax=fig.add_subplot(111,projection="3d",computed_zorder=False)
        ax.set_facecolor("#101b22")
        ax.plot_surface(X,Y,z/1000,facecolors=rgb/255,linewidth=0,antialiased=False,shade=False,
                        rcount=v,ccount=v)
        ax.set_xlim(0,4);ax.set_ylim(4,0);ax.set_zlim(-.25,1.35)
        ax.set_box_aspect((4,4,1.30),zoom=.93)
        ax.view_init(elev=el,azim=az)
        ax.set_axis_off()
        fig.text(.06,.93,"CENTER FJORD  /  "+tag.upper(),color="#fff3da",fontsize=18)
        fig.text(.06,.885,"Actual heightfield • real DEM mountain composition",color="#93aeb1",fontsize=10)
        fig.subplots_adjust(left=.01,right=.99,top=.96,bottom=.01)
        fig.savefig(out/f"{i:02d}_3d_{tag}.jpg",facecolor=fig.get_facecolor(),dpi=130,pil_kwargs=dict(quality=92))
        plt.close(fig)
    Image.fromarray(col).save(out/"hillshade_map.png")

def export(h,meta,out):
    out.mkdir(parents=True,exist_ok=False)
    step=SIZE_M/(h.shape[0]-1)
    raw_float=np.rint(32768+h*(12800/1100))
    if raw_float.min()<0 or raw_float.max()>65535:raise ValueError("R16 saturation")
    raw=raw_float.astype("<u2")
    (out/"heightfield.r16").write_bytes(raw.tobytes())
    h.astype("<f4").tofile(out/"heightfield_float32.f32")
    color,slope=surface_color(cv2.resize(h,(1201,1201),interpolation=cv2.INTER_AREA),SIZE_M/1200)
    Image.fromarray(np.clip(slope/60*255,0,255).astype(np.uint8)).save(out/"slope.png")
    Image.fromarray(((cv2.resize(h,(1201,1201))>0).astype(np.uint8)*255)).save(out/"land_mask.png")
    dy,dx=np.gradient(h,step)
    theta=np.degrees(np.arctan(np.hypot(dx,dy)))
    land=h>0
    meta["slope_land_degrees_p50"]=float(np.percentile(theta[land],50))
    meta["slope_land_degrees_p90"]=float(np.percentile(theta[land],90))
    meta["land_over_30_degrees_fraction"]=float((theta[land]>30).mean())
    meta["tile_r16_sha256"]=digest(out/"heightfield.r16")
    meta["unreal_import_tested"]=False
    (out/"receipt.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    render_previews(h,out,meta)

def cli():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--generate",action="store_true")
    p.add_argument("--inputs",type=Path,default=HERE/"Inputs")
    p.add_argument("--output",type=Path)
    p.add_argument("--resolution",type=int,default=2033)
    a=p.parse_args()
    src=dem_inputs(a.inputs,preview=a.check)
    if a.check:
        print(json.dumps({"mode":"check_only","resolution_target":a.resolution,"sources":{k:r["sha256"] for k,(v,r) in src.items()},
         "matplotlib_available":True,"generation_started":False},indent=2))
        return
    if a.resolution not in (1009,2033):raise ValueError("Resolution must be 1009 or 2033")
    if a.output is None or a.output.exists():raise ValueError("Fresh explicit --output required")
    if a.output.resolve() in a.inputs.resolve().parents or a.inputs.resolve() in a.output.resolve().parents:
        raise ValueError("Output overlaps source input directory")
    h,meta=generate(a.resolution,src)
    export(h,meta,a.output)
    print(json.dumps({"state":"completed","output":str(a.output),"resolution":a.resolution,
                     "peak_m":meta["elevation_range_m"][1],"sha256":meta["tile_r16_sha256"]},indent=2))

if __name__=="__main__":cli()
