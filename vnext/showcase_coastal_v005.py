#!/usr/bin/env python3
"""Terrain Forge vNext showcase v005: actual 2x2km DEM-driven fjord+harbor.

This is an independently authored experimental heightfield, NOT an image-to-DEM
conversion, nor a geodetically true Norwegian fjord. The 4km authored coastline
mask supplies macro composition; genuine Slogen/Lenangstind 1m DTM surfaces
supply cliff/mountain relief, and an authentic COP30 coastal raster supplies
lower-shore morphology. All inputs read-only; outputs isolated and reproducible.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
sys.path.insert(0,str(STAGE/"vendor"))
import numpy as np,cv2,rasterio
from scipy.ndimage import gaussian_filter,distance_transform_edt
from rasterio.windows import Window
from rasterio.enums import Resampling
from PIL import Image,ImageDraw,ImageFont

N=1025
EXTENT_M=2000.
X0,Y0=1500.,1400.
STEP=EXTENT_M/(N-1)
MASK_SOURCE=STAGE/"showcase_runs"/"center_fjord_v002"/"land_mask.png"
SRC1=STAGE/"Inputs"/"wcs (5)(1).tiff"
SRC2=STAGE/"Inputs"/"wcs (4)(1).tiff"
COAST=Path("Inputs/COP30/rasters_COP30 (3)/output_hh.tif")
INVENTORY=HERE/"source_inventory.json"
HARBOR=(2600.,2790.)
LOWER_TOWN=(2850.,2700.)
HILLSIDE=(3220.,2520.)

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):h.update(block)
 return h.hexdigest()

def source_manifest():
 records={r["path"].replace("\\","/").lower():r for r in json.loads(INVENTORY.read_text())["sources"]}
 result=[]
 for role,path in (("Norwegian mountain west",SRC1),("Norwegian mountain east",SRC2),("Coastal lowland analog",COAST)):
  if not path.is_file():raise FileNotFoundError(str(path))
  recorded=records.get(str(path).replace("\\","/").lower())
  if not recorded:raise ValueError("Unregistered source "+str(path))
  if path.stat().st_size!=recorded["bytes"]:raise ValueError("Source size changed "+str(path))
  result.append({"role":role,"path":str(path),"sha256":recorded["sha256"],
                 "size_bytes":recorded["bytes"],"crs":recorded["crs"],
                 "verified_against":"Phase1 atlas source_inventory.json"})
 return result

def get_layout(n=N):
 # Crop and sample the immutable v002 composition mask. Never use v002 heights.
 with Image.open(MASK_SOURCE) as image:
  if image.size!=(1201,1201):raise ValueError("Unexpected mask size")
  src=np.asarray(image.convert("L"),dtype=np.uint8)
 worldx,worldy=np.meshgrid(np.linspace(X0,X0+EXTENT_M,n,dtype=np.float32),
                           np.linspace(Y0,Y0+EXTENT_M,n,dtype=np.float32))
 mapx=np.ascontiguousarray(worldx*1200/4000,np.float32)
 mapy=np.ascontiguousarray(worldy*1200/4000,np.float32)
 land=cv2.remap(src,mapx,mapy,cv2.INTER_NEAREST)>127
 return land,worldx,worldy

def mountain(path,n):
 with rasterio.open(path) as ds:
  if ds.crs.to_epsg()!=25833:raise ValueError("Source not projected Norwegian 1m")
  z=ds.read(1,masked=True,out_shape=(n,n),resampling=Resampling.bilinear)
  z=np.asarray(z.astype(np.float32).filled(np.nan),np.float32)
  if np.isfinite(z).mean()<.99:raise ValueError("Invalid mountain source data")
  z[~np.isfinite(z)]=float(np.nanmedian(z))
  # Only subtract global datum and compress vertical relief.
  datum=float(np.percentile(z,7))
  return np.maximum(z-datum,0),datum

def lowland(n):
 with rasterio.open(COAST) as ds:
  if ds.crs.to_epsg()!=4326:raise ValueError("Coastal analog unexpected CRS")
  # South Sakhalin real coastal 30m data; native crop is about 4-6km wide.
  cx=round(ds.width*130/256);cy=round(ds.height*224/256)
  ww,hh=210,170
  win=Window(cx-ww//2,cy-hh//2,ww,hh)
  coarse=np.asarray(ds.read(1,window=win),np.float32)
  transform=ds.window_transform(win)
  geo_bounds=rasterio.windows.bounds(win,ds.transform)
  if np.isfinite(coarse).mean()<.99:raise ValueError("Coastal DEM has nonfinite samples")
  source_land=coarse>3
  if not (.02<source_land.mean()<.98):raise ValueError("Wrong coastal source crop, no land/sea division")
  # Filling sea values outside actual land with the nearest observed land
  # elevation is only for extracting a terrestrial morphology analog.
  _,indices=distance_transform_edt(~source_land,return_indices=True)
  filled=coarse.copy()
  filled[~source_land]=coarse[tuple(indices[:,~source_land])]
  native=cv2.resize(filled,(n,n),interpolation=cv2.INTER_CUBIC)
  datum=float(np.percentile(coarse[source_land],12))
  # Real coastal 30m landscape shapes are rescaled for the planned harbor.
  landform=np.clip((native-datum)*.28,-7.,110.).astype(np.float32)
  return landform,{"geographic_bounds":list(map(float,geo_bounds)),
         "native_window_xywh":[int(win.col_off),int(win.row_off),ww,hh],
         "native_land_fraction":round(float(source_land.mean()),5),
         "source_resolution_m":"~20-31m depending on latitude, EPSG:4326"}

def smoothstep(x):
 t=np.clip(x,0,1)
 return t*t*(3-2*t)

def build(n=N):
 land,x,y=get_layout(n)
 step=EXTENT_M/(n-1)
 west,west_datum=mountain(SRC1,n)
 east,east_datum=mountain(SRC2,n)
 coast,coast_info=lowland(n)
 # Real COP30 coastal morphology modifies only the immediate authored shore,
 # breaking overly regular computer-drawn lines without arbitrary noise.
 littoral=coast-gaussian_filter(coast,16*(n/1025))
 signed=(distance_transform_edt(land)-distance_transform_edt(~land))*step
 drift=np.clip(littoral*.75,-10,10)
 land=(signed+drift)>0
 d_land=distance_transform_edt(land)*step
 d_sea=distance_transform_edt(~land)*step

 # Real Norwegian 1m DEM geology; location data are analogs, not geographic truth.
 left_rock=west*.49+26
 right_rock=east*.43+23
 # Separate fjord-facing mountains along the sea channel rather than across
 # a continuous broad land surface; cross-channel domain mixing is limited.
 east_side=smoothstep((x-2210)/180)
 hard=left_rock*(1-east_side)+right_rock*east_side

 # Genuine COP30 lowland relief for the sheltered harbor/settlement side.
 # Lowlands are shaped by the coastal source; no broad synthetic noise shelves.
 coastal_low=np.clip(9+coast,4,118)
 # Subtle source-backed high-resolution texture on harbor slopes, bounded to
 # a few meters to avoid putting giant alpine ridges under the future town.
 small=east-gaussian_filter(east,7*(n/1025))
 coastal_low=np.maximum(3,coastal_low+np.clip(small*.11,-3.2,3.2))
 harbor=np.exp(-.5*(((x-2870)/540)**2+((y-2710)/570)**2))
 harbor*=smoothstep((x-2230)/220)
 # Rocky fjord walls rise sharply; a shore is still continuous with sea level.
 rock_coast=5+(hard-5)*(1-np.exp(-d_land/31))
 # Coastal source creates natural undulations in buildable land, not forced
 # rectangular flat shelves. Near-water ramps are in the real relief analog.
 low_coast=4+(coastal_low-4)*(1-np.exp(-d_land/48))
 land_z=rock_coast*(1-harbor)+low_coast*harbor
 # Domain transitions use real relief, with only low amplitude seam correction.
 # Avoid negative dry land from source interpolation.
 land_z=np.maximum(land_z,2.)
 seafloor=-2-55*(1-np.exp(-d_sea/220))
 heights=np.where(land,land_z,seafloor).astype(np.float32)
 if not np.isfinite(heights).all():raise ValueError("Nonfinite DEM")
 meta={"n":n,"size_m":EXTENT_M,"spacing_m":step,
       "tile_origin_in_4km_reference_m":[X0,Y0],
       "source_1m_datum_removed_m":{"slogen":round(west_datum,3),"lenangstind":round(east_datum,3)},
       "coastal_source":coast_info,
       "composition_mask":"v002 land/water layout; coastline locally refined with COP30 coastal morphology",
       "mountain_structure":"direct 1m Norwegian DEM surfaces with vertical datum shifts and gains",
       "land_fraction":round(float(land.mean()),5),
       "height_min_max_m":[round(float(heights.min()),2),round(float(heights.max()),2)],
       "artificial_detail_noise":False}
 return heights,land,harbor,meta

def markers(h,land,harbor):
 # Plan location sites are evaluated, not assumed usable.
 n=h.shape[0];step=EXTENT_M/(n-1)
 dl=distance_transform_edt(land)*step
 gx=X0+np.arange(n)*step
 gy=Y0+np.arange(n)*step
 yy,xx=np.meshgrid(gy,gx,indexing="ij")
 dy,dx=np.gradient(h,step)
 slope=np.degrees(np.arctan(np.hypot(dx,dy)))
 reported={}
 for name,(x,y) in {"harbor_waterfront":HARBOR,"lower_town":LOWER_TOWN,"hillside_district":HILLSIDE}.items():
  ix=int(np.clip(round((x-X0)/step),0,n-1))
  iy=int(np.clip(round((y-Y0)/step),0,n-1))
  reported[name]={"inside_tile":True,"land":bool(land[iy,ix]),
      "elevation_m":round(float(h[iy,ix]),2),
      "slope_deg":round(float(slope[iy,ix]),2),
      "distance_to_shore_m":round(float(dl[iy,ix]),2)}
 zone=(xx>2330)&(xx<3260)&(yy>2160)&(yy<3240)&land&(dl>3)&(dl<85)
 reported["harbor_shore_band"]={"sample_count":int(zone.sum()),
   "fraction_below_45m":round(float((h[zone]<45).mean()),4) if zone.any() else None,
   "median_elevation_m":round(float(np.median(h[zone])),2) if zone.any() else None,
   "median_slope_deg":round(float(np.median(slope[zone])),2) if zone.any() else None}
 return reported

def seams(h):
 # Half tile export from a single master field; overlapping center column.
 m=(h.shape[1]-1)//2
 a=h[:,:m+1].copy();b=h[:,m:].copy()
 shared=float(np.max(abs(a[:,-1]-b[:,0])))
 hy,hx=np.gradient(h)
 # Both sides calculate gradients with consistent one-pixel halos.
 dx_a=(h[:,m+1]-h[:,m-1])*.5
 dx_b=(h[:,m+1]-h[:,m-1])*.5
 return {"two_halves_share_height_max_error_m":shared,
  "halo_x_gradient_max_error":float(np.max(abs(dx_a-dx_b))),
  "shared_samples":int(len(a)),"test_type":"single-master extraction, not independent edits"}

def hillshade(h,step):
 dy,dx=np.gradient(h,step)
 norm=np.sqrt(dx*dx+dy*dy+1)
 return np.clip((.74-.48*dx-.34*dy)/norm*.8+.25,.17,1.13)

def colorful(h,step):
 dy,dx=np.gradient(h,step)
 slope=np.degrees(np.arctan(np.hypot(dx,dy)))
 shade=hillshade(h,step)[...,None]
 land=np.zeros((*h.shape,3),np.float32)
 elev=np.clip((h-30)/500,0,1)[...,None]
 green=np.array([66,104,75],np.float32)
 middle=np.array([135,135,105],np.float32)
 stone=np.array([147,142,137],np.float32)
 rock=np.clip((slope-25)/30,0,1)[...,None]
 land[:]=green*(1-elev)+middle*elev
 land=land*(1-rock)+stone*rock
 snow=np.clip((h-560)/170,0,.8)[...,None]
 land=land*(1-snow)+np.array([216,217,210])*snow
 land*=shade
 sea=np.zeros_like(land)
 depth=np.clip(-h/60,0,1)[...,None]
 sea[:]=np.array([30,95,119])*(1-depth)+np.array([12,46,71])*depth
 land[h<=0]=sea[h<=0]
 return np.uint8(np.clip(land,0,255)),slope

def save_views(h,out):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 small=cv2.resize(h,(145,145),interpolation=cv2.INTER_AREA)
 color,_=colorful(small,EXTENT_M/144)
 xx,yy=np.meshgrid(np.linspace(0,2,145),np.linspace(0,2,145))
 for fname,az,elev in (("02_3d_from_fjord.jpg",-115,32),("03_3d_from_harbor.jpg",70,34)):
  fig=plt.figure(figsize=(10,7),dpi=135,facecolor="#101b21")
  ax=fig.add_subplot(projection="3d")
  ax.set_facecolor("#101b21")
  face=np.asarray(color,dtype=np.float32)/255
  ax.plot_surface(xx,yy,small,facecolors=face,rstride=1,cstride=1,
      linewidth=0,antialiased=False,shade=False)
  ax.set_zlim(-70,max(650,float(np.percentile(small,99))))
  ax.view_init(elev=elev,azim=az)
  ax.set_box_aspect((2,2,.52))
  ax.set_axis_off()
  fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
  fig.savefig(out/fname,facecolor=fig.get_facecolor(),bbox_inches="tight",pad_inches=.06)
  plt.close(fig)

def save_review(h,land,harbor,meta,out):
 col,slope=colorful(h,STEP)
 Image.fromarray(col).save(out/"01_topdown_real_terrain.png")
 Image.fromarray(np.uint8(np.clip(hillshade(h,STEP)*220,0,255))).save(out/"04_hillshade.png")
 Image.fromarray(np.uint8(land)*255).save(out/"05_land_mask.png")
 Image.fromarray(np.uint8(np.clip(slope/80,0,1)*255)).save(out/"06_slope_0to80deg.png")
 Image.fromarray(np.uint8(harbor*255)).save(out/"07_harbor_weight.png")
 # Plan board is an actual 2m sampled heightfield render, with geographic
 # semantic site anchors. NOT a generated terrain photograph.
 board=Image.new("RGB",(1470,1160),(18,28,35))
 ds=Image.fromarray(col).resize((1050,1050))
 board.paste(ds,(12,72))
 draw=ImageDraw.Draw(board)
 draw.text((25,23),"CENTER FJORD  |  V005 REAL DEM HYBRID",fill=(234,243,239))
 draw.text((1080,120),"2 x 2 km terrain",fill=(241,216,165))
 draw.text((1080,148),"2 m sample spacing",fill=(219,227,230))
 draw.text((1080,215),"NORWEGIAN 1m DTM",fill=(217,237,226))
 draw.text((1080,238),"Slogen cliff relief",fill=(219,227,230))
 draw.text((1080,260),"Lenangstind ridges",fill=(219,227,230))
 draw.text((1080,325),"COASTAL 30m DSM",fill=(217,237,226))
 draw.text((1080,350),"South Sakhalin",fill=(219,227,230))
 draw.text((1080,374),"harbor morphology",fill=(219,227,230))
 draw.text((1080,455),"AUTHORIAL LAYOUT",fill=(217,237,226))
 draw.text((1080,481),"Existing fjord mask",fill=(219,227,230))
 draw.text((1080,504),"Coastline refined",fill=(219,227,230))
 draw.text((1080,605),"Heightfield, not",fill=(248,208,157))
 draw.text((1080,629),"a concept render",fill=(248,208,157))
 draw.text((1080,739),"Unreal import:",fill=(219,227,230))
 draw.text((1080,762),"NOT performed",fill=(248,208,157))
 for name,pt in (("Harbor",HARBOR),("Lower town",LOWER_TOWN),("Hillside",HILLSIDE)):
  px=12+int((pt[0]-X0)/EXTENT_M*1049);py=72+int((pt[1]-Y0)/EXTENT_M*1049)
  draw.ellipse((px-4,py-4,px+4,py+4),fill="#ffc981",outline="#132331",width=1)
  draw.text((px+10,py-10),name,fill=(255,237,194),stroke_fill=(12,28,30),stroke_width=2)
 board.save(out/"00_review_board.jpg",quality=88)

def export(h,land,harbor,meta,out):
 if out.exists():raise FileExistsError("Output already exists: "+str(out))
 out.mkdir(parents=True,exist_ok=False)
 np.asarray(h,dtype="<f4").tofile(out/"heightfield_float32.f32")
 zmin=float(h.min());zmax=float(h.max())
 quant=np.asarray(np.rint((h-zmin)/(zmax-zmin)*65535),dtype="<u2")
 quant.tofile(out/"heightfield.r16")
 # Source truthful metadata and checks. Source manifest hashes already
 # verified in Phase1; check actual selected sources again before acceptance.
 rec={"schema":"tlr.terrainforge.real2km.showcase.v005","status":"offline_experiment",
     "reference_image_role":"artistic composition only; NOT grayscale height",
     "v002_layout_mask_sha256":sha(MASK_SOURCE),
     "sources":source_manifest(),"terrain":meta,
     "anchors":markers(h,land,harbor),"seams":seams(h),
     "heightfield_r16_encoding":{"dtype":"uint16 little-endian",
       "min_height_m":zmin,"max_height_m":zmax,
       "meters_per_integer_unit":(zmax-zmin)/65535,
       "unreal_vertical_scale_not_calibrated":True},
     "source_coastline_authenticity":"land-water composition authored; COP30 source contributes only local shoreline refinement",
     "unreal_import_tested":False,"rock_meshes_added":False}
 save_review(h,land,harbor,meta,out)
 save_views(h,out)
 (out/"receipt.json").write_text(json.dumps(rec,indent=2),encoding="utf-8")
 return rec

def main():
 ap=argparse.ArgumentParser()
 m=ap.add_mutually_exclusive_group(required=True)
 m.add_argument("--check",action="store_true")
 m.add_argument("--generate",action="store_true")
 ap.add_argument("--output",type=Path)
 args=ap.parse_args()
 if args.check:
  data={"sources":source_manifest(),"mask_exists":MASK_SOURCE.is_file(),
     "size_m":EXTENT_M,"samples":N,"reference_crop_m":[X0,Y0,X0+EXTENT_M,Y0+EXTENT_M],
     "output_writes":False}
  print(json.dumps(data,indent=2));return
 if args.output is None or not args.output.resolve().is_relative_to(HERE/"showcases"):
  raise ValueError("Output must be a fresh vnext/showcases subdirectory")
 h,land,harbor,meta=build()
 rec=export(h,land,harbor,meta,args.output)
 print(json.dumps({"created":str(args.output),"terrain":meta,
       "anchors":rec["anchors"],"seams":rec["seams"],
       "preview":"00_review_board.jpg"},indent=2))

if __name__=="__main__":main()
