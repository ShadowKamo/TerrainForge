#!/usr/bin/env python3
"""Terrain Forge vNext Phase 3: feature-conditioned geological detail transfer.

Aligns small authentic 1m DEM residual patches to ridge, gully and steep-slope
features detected on the withheld target's *30m coarse control only*.
No access to target fine elevation until scoring, no model inference claims,
no random height noise, no modification to earlier versions.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"vendor"))
import cv2, numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw
import source_atlas as atlas
import residual_lab as lab
import geology_matching as geo

N=384
P=96
WINDOWS=geo.WINDOWS
DONOR_WINDOWS=geo.DONOR_WINDOWS
TYPES=("gully","ridge","cliff")
VERSION="feature-conditioned-0.1"

def sample_axis(index, coarse_size, high_size=N):
    return float(index)*(high_size-1)/(coarse_size-1)

def features(control, limit_per_type=3):
    """Detect local ridge / valley / cliff cues using only coarse DEM."""
    z=np.ascontiguousarray(control,dtype=np.float32)
    if z.ndim!=2 or min(z.shape)<8:raise ValueError("Bad coarse control")
    smooth=gaussian_filter(z,.75)
    dy,dx=np.gradient(smooth,30.)
    slope=np.hypot(dx,dy)
    lap=cv2.Laplacian(np.ascontiguousarray(smooth),cv2.CV_32F,ksize=3)/(30**2)
    flow=geo.flow_accum(smooth)
    abs_lap=np.abs(lap)
    s_hi=max(float(np.percentile(slope,72)),.04)
    curve_hi=max(float(np.percentile(abs_lap,72)),.00008)
    selected=[]
    for kind in TYPES:
        ranked=[]
        for y in range(2,z.shape[0]-2):
            for x in range(2,z.shape[1]-2):
                sl=float(slope[y,x]);c=float(lap[y,x]);f=float(flow[y,x])
                if kind=="gully":
                    if f<4 or c<0:continue
                    rank=f*(1.+max(c,0)/curve_hi)*max(sl,.05)
                elif kind=="ridge":
                    if c>-curve_hi*.6 or sl<s_hi*.3:continue
                    rank=(-c/curve_hi)*max(sl,.1)
                else:
                    if sl<s_hi or f>=8:continue
                    rank=sl/s_hi+.4*abs(c)/curve_hi
                y0=max(0,y-2);y1=min(z.shape[0],y+3)
                x0=max(0,x-2);x1=min(z.shape[1],x+3)
                neighbourhood=z[y0:y1,x0:x1]
                shape=np.asarray(cv2.resize(neighbourhood,(5,5)),np.float32)
                shape=(shape-shape.mean())/max(float(shape.std()),1.)
                descriptor=(sl, c, f, float(np.std(neighbourhood)),float(dx[y,x]),float(dy[y,x]))
                ranked.append((float(rank),x,y,descriptor,shape))
        ranked.sort(key=lambda e:(-e[0],e[2],e[1]))
        picked=[]
        for rank,x,y,desc,shape in ranked:
            if all((x-xx)**2+(y-yy)**2>=5 for xx,yy in picked):
                selected.append({"type":kind,"x":x,"y":y,"rank":rank,
                  "descriptor":desc,"shape":shape})
                picked.append((x,y))
                if len(picked)>=limit_per_type:break
    # Never invent features when coarse data does not support them.
    return sorted(selected,key=lambda f:(f["y"],f["x"],f["type"]))

def descriptor_distance(t,d):
    # Same geological process / class. Source/candidate orientation is
    # physically aligned afterwards using the coarse gradient vector.
    a=np.array(t["descriptor"],np.float64)
    b=np.array(d["descriptor"],np.float64)
    slope=abs(math.log((a[0]+.06)/(b[0]+.06)))
    curv=abs(math.log((abs(a[1])+.0002)/(abs(b[1])+.0002)))
    drain=abs(math.log1p(a[2])-math.log1p(b[2]))
    relief=abs(math.log((a[3]+2)/(b[3]+2)))
    shape=float(np.mean((t["shape"]-d["shape"])**2))
    return 1.5*slope+.8*curv+.3*drain+.4*relief+.1*shape

def donor_index(root,excluded):
    """All donor content from physically separate source files."""
    catalog=[]
    for j,name in enumerate(atlas.NOR_FILES):
        if j==excluded:continue
        for xy in DONOR_WINDOWS:
            fine=lab.get_window(root/name,*xy,N)
            low=lab.coarse(fine,30)
            rem=lab.residual(fine)
            for f in features(low,limit_per_type=5):
                cx=sample_axis(f["x"],low.shape[1])
                cy=sample_axis(f["y"],low.shape[0])
                if min(cx,cy,N-cx,N-cy)<P/2+1:continue
                patch=cv2.getRectSubPix(np.asarray(rem,np.float32),(P,P),(cx,cy))
                catalog.append({"source_index":j,"source":name,"source_xy":list(xy),
                                "kind":f["type"],"feature":f,"patch":patch})
    return catalog

def select(t,catalog,used_sources=None):
    pool=[z for z in catalog if z["kind"]==t["type"]]
    if not pool:return None
    # Rank by coarse-only local terrain information, not withheld fine truth.
    return min(pool,key=lambda z:(descriptor_distance(t,z["feature"]),
      z["source_index"],z["source_xy"][1],z["source_xy"][0],
      z["feature"]["y"],z["feature"]["x"]))

def normalized_patch(r):
    """Separate real 1m structure from its larger donor elevation trend."""
    high=gaussian_filter(r,2.2)
    mid=gaussian_filter(r,9)
    # Large donor shape is less transferrable than 1-15m features.
    return np.asarray((r-high)*.62+(high-mid)*.80+(mid-gaussian_filter(r,19))*.32,np.float32)

def oriented_patch(target,donor):
    t=np.asarray(target["descriptor"]);d=np.asarray(donor["feature"]["descriptor"])
    source=np.asarray(donor["patch"],np.float32)
    a=math.degrees(math.atan2(t[5],t[4])-math.atan2(d[5],d[4]))
    M=cv2.getRotationMatrix2D((P/2,P/2),a,1.)
    moved=cv2.warpAffine(source,M,(P,P),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    signal=normalized_patch(moved)
    # Explicitly bounded local displacement, source amplitude not manufactured.
    ratio=np.clip((t[0]+.1)/(d[0]+.1),.55,1.4)
    signal=np.clip(signal*.65*ratio,-6,6)
    yy,xx=np.ogrid[:P,:P]
    radius=np.sqrt(((xx-P/2)/(P/2))**2+((yy-P/2)/(P/2))**2)
    edge=np.clip((1-radius)/.22,0,1)
    edge=edge*edge*(3-2*edge)
    return signal*edge.astype(np.float32),edge.astype(np.float32),float(a)

def transfer(control,catalog):
    """Composite patches only where real coarse ridge/valley structure exists."""
    baseline=lab.enforce_coarse(lab.resize(control,N),control,iters=6)
    delta=np.zeros((N,N),np.float32)
    weights=np.zeros_like(delta)
    flow=geo.flow_accum(control)
    ch=(flow>=max(4.,float(np.percentile(flow,88)))).astype(np.float32)
    ch=cv2.GaussianBlur(lab.resize(ch,N),(0,0),sigmaX=8)
    ch=np.clip(ch,0,1)
    placed=[]
    for feature in features(control):
        donor=select(feature,catalog)
        if donor is None:continue
        patch,alpha,angle=oriented_patch(feature,donor)
        cx=int(round(sample_axis(feature["x"],control.shape[1])))
        cy=int(round(sample_axis(feature["y"],control.shape[0])))
        x0=cx-P//2;y0=cy-P//2;x1=x0+P;y1=y0+P
        if x0<0 or y0<0 or x1>N or y1>N:continue
        # Preserve established D8 flow channels when adding rock ribs/cliffs.
        if feature["type"]!="gully":
            protect=1-.9*ch[y0:y1,x0:x1]
        else:
            protect=.45+.55*ch[y0:y1,x0:x1]
        layer=patch*protect
        delta[y0:y1,x0:x1]+=layer
        weights[y0:y1,x0:x1]+=alpha
        placed.append({"type":feature["type"],"target_coarse_px":[feature["x"],feature["y"]],
                       "source":donor["source"],"source_window":donor["source_xy"],
                       "rotation_degrees":round(angle,1),
                       "match_score":round(descriptor_distance(feature,donor["feature"]),3),
                       "max_offset_m":round(float(np.max(np.abs(layer))),3)})
    # Overlaps are averaged rather than amplified, and no lowland detail added
    # where coarse geography identifies no compatible landform.
    detail=delta/np.maximum(weights,1)
    result=lab.enforce_coarse(baseline+detail,control,iters=6)
    return baseline,result,{"placements":placed,"feature_counts":{k:sum(t["type"]==k for t in placed) for k in TYPES},
            "changed_fraction":round(float((abs(result-baseline)>.05).mean()),4),
            "max_reconstruction_offset_m":round(float(np.max(abs(result-baseline))),3)}

def hf_energy(z):
    return float(np.std(z-gaussian_filter(z,10)))

def evaluate(root,target_idx,xy,catalog):
    truth=lab.get_window(root/atlas.NOR_FILES[target_idx],*xy,N)
    control=lab.coarse(truth,30)
    base,enh,meta=transfer(control,catalog)
    metrics={"baseline":lab.metric(truth,base,control),"conditioned":lab.metric(truth,enh,control)}
    for k,z in [("baseline",base),("conditioned",enh)]:
        metrics[k]["highfreq_rms_m"]=round(hf_energy(z),4)
        metrics[k]["highfreq_rms_abs_error_m"]=round(abs(hf_energy(z)-hf_energy(truth)),4)
    return {"target_source":atlas.NOR_FILES[target_idx],"target_xy":list(xy),
       "metrics":metrics,"details":meta},(truth,base,enh)

def render_panel(imgs,rows,out):
    sheet=Image.new("RGB",(384*3,(384+30)*len(imgs)),(22,29,36))
    dr=ImageDraw.Draw(sheet)
    for n,(truth,base,enh) in enumerate(imgs):
        offset=n*(384+30)
        for j,z in enumerate((truth,base,enh)):
            gy,gx=np.gradient(z)
            sh=np.clip(.67-(gx*.17+gy*.24),.17,1.)
            lo,hi=np.percentile(truth,[3,97])
            light=100+110*np.clip((z-lo)/max(hi-lo,1),0,1)
            g=np.uint8(np.clip(light*sh,0,255))
            rgb=Image.fromarray(np.stack([g]*3,axis=-1))
            sheet.paste(rgb,(j*384,offset+25))
        for j,name in enumerate(("Withheld 1m truth","Fair 30m baseline","Feature-conditioned")):
            dr.text((j*384+7,offset+5),name,fill=(246,241,224))
    sheet.save(out,optimize=True)

def benchmark(out):
    if out.exists():raise FileExistsError("Refuse to overwrite existing Phase 3 results")
    root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
    catalogs={i:donor_index(root,i) for i in range(3)}
    if min(len(v) for v in catalogs.values())<10:raise ValueError("Insufficient real donor features")
    results=[];images=[]
    for i in range(3):
        for xy in WINDOWS:
            row,triplet=evaluate(root,i,xy,catalogs[i])
            results.append(row)
            if len(images)<3:images.append(triplet)
    summary={}
    for key in ("rmse_m","slope_gradient_mae","coarse_mae_m","highfreq_rms_abs_error_m"):
        summary[key]={k:round(float(np.mean([r["metrics"][k][key] for r in results])),4)
                     for k in ("baseline","conditioned")}
    wins={key:sum(r["metrics"]["conditioned"][key]<r["metrics"]["baseline"][key] for r in results)
        for key in summary}
    summary["wins_out_of_9"]=wins
    summary["num_holdouts"]=len(results)
    summary["total_placed_patches"]=sum(len(r["details"]["placements"]) for r in results)
    summary["holdout_sources_disjoint_from_donor_sources"]=True
    summary["candidate_approved_for_center_fjord"]=bool(wins["rmse_m"]>=6 and
        wins["slope_gradient_mae"]>=6 and
        summary["rmse_m"]["conditioned"]<=summary["rmse_m"]["baseline"] and
        summary["slope_gradient_mae"]["conditioned"]<=summary["slope_gradient_mae"]["baseline"])
    report={"schema":"tlr.terrainforge.feature-conditioned.v1","version":VERSION,
       "source_sha256":{n:atlas.digest(root/n) for n in atlas.NOR_FILES},
       "catalog_counts":{atlas.NOR_FILES[i]:len(catalogs[i]) for i in catalogs},
       "method":"30m drainage/ridge/cliff skeleton -> source-disjoint 1m donor feature -> local orientation -> 96m residual -> coarse-elevation projection",
       "summary":summary,"holdouts":results}
    out.mkdir(parents=True,exist_ok=False)
    (out/"benchmark_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    render_panel(images,results[:3],out/"feature_conditioned_comparison.png")
    print(json.dumps(summary,indent=2))

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--benchmark",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    if args.check:
        print(json.dumps({"version":VERSION,"expected_holdouts":9,
            "donor_source_isolation":True,"uses_target_fine_only_for_scoring":True,
            "source_catalog":list(atlas.NOR_FILES),"no_random_noise":True,
            "generation_started":False},indent=2));return
    if args.output is None or not args.output.resolve().is_relative_to(HERE/"results"):
        raise ValueError("Fresh --output path must be inside vnext/results")
    benchmark(args.output)

if __name__=="__main__":main()
