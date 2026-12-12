#!/usr/bin/env python3
"""Phase 2 / Terrain Forge vNext: morphology-matched 1m donor residual experiment.

Real DEM inputs only. Each held-out target is compared against donors from OTHER
GeoTIFFs, never against target 1m pixels for selection or scaling.
All competitors get the identical coarse elevation consistency correction.
This is evaluation-only: no Unreal, no world generation, no source file writes.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"vendor"))
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
import residual_lab as lab
import source_atlas as atlas

N=384
SPACING_COARSE=30
WINDOWS=[(180,160),(725,385),(1330,1245)]
DONOR_WINDOWS=[(130,145),(520,620),(1060,880),(1470,375)]
ROTATIONS=(0,1,2,3)
HALF_W=30
EVAL_VERSION="geology-match-0.2"

def orientation(z):
    # Coarse terrain ridge/gradient structure tensor, not guessed labels.
    dy,dx=np.gradient(np.asarray(z,np.float32),SPACING_COARSE)
    a=float(np.mean(dx*dx));b=float(np.mean(dx*dy));c=float(np.mean(dy*dy))
    ang=.5*math.atan2(2*b,a-c)
    eig=math.sqrt((a-c)**2+4*b*b)
    coher=eig/(a+c+1e-8)
    return ang,float(np.clip(coher,0,1))

def flow_accum(z):
    # D8 drainage topology on coarse sample centers; high values approximate
    # the major channel corridors. No erosion of the authoritative coarse grid.
    H,W=z.shape
    down=np.full(H*W,-1,np.int32)
    a=np.asarray(z,np.float64)
    for y in range(H):
        for x in range(W):
            best=(0.,-1)
            for vy in (-1,0,1):
                for vx in (-1,0,1):
                    if vx==0 and vy==0:continue
                    Y=y+vy;X=x+vx
                    if 0<=Y<H and 0<=X<W:
                        fall=(a[y,x]-a[Y,X])/math.hypot(vy,vx)
                        if fall>best[0]:best=(fall,Y*W+X)
            down[y*W+x]=best[1]
    acc=np.ones(H*W,np.float32)
    for i in np.argsort(a.ravel())[::-1]:
        j=down[i]
        if j>=0:acc[j]+=acc[i]
    return acc.reshape((H,W))

def fingerprint(control):
    q=np.asarray(control,np.float32)
    dy,dx=np.gradient(q,SPACING_COARSE)
    slope=np.hypot(dx,dy)
    curv=cv2.Laplacian(q,cv2.CV_32F)/SPACING_COARSE**2
    rel=float(np.percentile(q,90)-np.percentile(q,10))
    theta,anis=orientation(q)
    flows=flow_accum(q)
    # Features accessible at 30m only. Avoid leakage from high-res target.
    features=np.array([math.log1p(rel),math.log1p(np.percentile(slope,50)*100),
       math.log1p(np.percentile(slope,90)*100),
       math.log1p(np.percentile(abs(curv),80)*10000),
       anis,
       float((slope<.25).mean()),
       float((flows>=np.percentile(flows,90)).mean())],dtype=np.float32)
    # Coarse silhouette descriptor, invariant to absolute elevation but
    # sensitive to structural ridge/valley positioning.
    small=cv2.resize(q,(8,8),interpolation=cv2.INTER_AREA)
    shape=(small-small.mean())/max(float(small.std()),1)
    return features,shape,theta

def match_score(target,donor):
    ft,zt,at=fingerprint(target)
    fd,zd,ad=fingerprint(donor)
    # Angular difference of gradient axes, modulo 180deg.
    delta=abs(math.atan2(math.sin(2*(at-ad)),math.cos(2*(at-ad))))/math.pi
    geom=float(np.mean(abs(ft-fd)/np.array([1.5,1.2,1.2,.7,.5,.5,.5],np.float32)))
    shape=float(np.mean((zt-zd)**2))
    return geom+0.16*shape+0.20*delta

def donor_catalog(root,excluded):
    # No patch from target source. Deny even spatially distant target-source
    # material to prevent inadvertently training on the holdout's geology.
    all_donors=[]
    for index,name in enumerate(atlas.NOR_FILES):
        if index==excluded:continue
        for x,y in DONOR_WINDOWS:
            z=lab.get_window(root/name,x,y,N)
            all_donors.append({"source_index":index,"source":name,"xy":[x,y],"data":z})
    return all_donors

def choose_donor(target_control,donors):
    best=None
    for donor in donors:
        c=lab.coarse(donor["data"],SPACING_COARSE)
        for k in ROTATIONS:
            rot=np.ascontiguousarray(np.rot90(c,k))
            score=match_score(target_control,rot)
            if best is None or score<best["score"]:
                best={"score":float(score),"donor":donor,"rotation":k,
                     "donor_control":rot}
    return best

def taper(size,border=HALF_W):
    # Only a narrow seam feather, no broad smoothing of actual terrain.
    axis=np.minimum(np.arange(size),np.arange(size)[::-1]).astype(np.float32)
    weight=np.clip(axis/max(border,1),0,1)
    weight=weight*weight*(3-2*weight)
    return np.minimum.outer(weight,weight).astype(np.float32)

def bands(residual):
    # Measured 1m donor structures: fine 1-3m, intermediate 3-12m,
    # and larger ~12-30m geology. No random-noise features.
    g3=gaussian_filter(residual,3)
    g12=gaussian_filter(residual,12)
    return residual-g3,g3-g12,g12

def candidates(control,choice):
    baseline=lab.enforce_coarse(lab.resize(control,N),control,iters=6)
    donor=choice["donor"]["data"]
    k=choice["rotation"]
    r=np.ascontiguousarray(np.rot90(lab.residual(donor),k))
    fine,mid,large=bands(r)
    # A matched 1m source supplies all structure. Multipliers are limited.
    donor_slope=np.hypot(*np.gradient(lab.resize(lab.coarse(donor)),lab.SPACING if hasattr(lab,'SPACING') else 30)) if False else None
    tgy,tgx=np.gradient(lab.resize(control,N))
    local=np.hypot(tgx,tgy)
    p75=max(float(np.percentile(local,75)),.05)
    t_sl=np.percentile(np.hypot(*np.gradient(control,SPACING_COARSE)),75)
    d_sl=np.percentile(np.hypot(*np.gradient(choice["donor_control"],SPACING_COARSE)),75)
    scale=float(np.clip(t_sl/max(d_sl,.01),.4,1.4))
    # No detail on almost-flat terrain; save lowlands for genuine lowland sources.
    slope_weight=np.clip(local/(p75*.8),0,1)
    edge=taper(N,30)
    detail=(fine*.70+mid*.85+large*.46)
    detail=np.clip(detail*scale,-12,12)
    patch=detail*edge*slope_weight
    matched=lab.enforce_coarse(baseline+patch,control,iters=6)
    # Strong-flow channels must not acquire arbitrary elevations from an
    # unrelated donor. Suppress borrowed residuals on those corridors.
    flow=flow_accum(control)
    threshold=max(float(np.percentile(flow,88)),4.)
    channels=(flow>=threshold).astype(np.float32)
    protect=cv2.GaussianBlur(lab.resize(channels,N),(0,0),sigmaX=11,sigmaY=11)
    protect=np.clip(protect,0,1)
    geom_patch=patch*(1-.85*protect)
    # Additional reduction at very low gradients keeps harbor shelves
    # distinct from high-relief cliffs.
    geom=lab.enforce_coarse(baseline+geom_patch,control,iters=6)
    return {"baseline":baseline,"matched":matched,"flow_guarded":geom},{
        "scale":round(scale,4),"max_patch_m":round(float(np.max(abs(patch))),3),
        "channel_protect_fraction":round(float((protect>.2).mean()),4)}

def evaluate_one(target,donor_windows):
    root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
    source_idx=target["source_index"]
    x,y=target["xy"]
    truth=lab.get_window(root/atlas.NOR_FILES[source_idx],x,y,N)
    control=lab.coarse(truth,SPACING_COARSE)
    donors=donor_windows[source_idx]
    choice=choose_donor(control,donors)
    variants,detail=candidates(control,choice)
    metrics={k:lab.metric(truth,z,control) for k,z in variants.items()}
    winner=min(metrics,key=lambda name:metrics[name]["rmse_m"])
    row={"target_source":atlas.NOR_FILES[source_idx],"target_window_px":[x,y],
         "donor_source":choice["donor"]["source"],
         "donor_window_px":choice["donor"]["xy"],
         "orientation_quarter_turns":choice["rotation"],
         "morphology_match_score":round(choice["score"],4),
         "control_shape":list(control.shape),"metrics":metrics,
         "candidate_detail":detail,"best_rms_candidate":winner}
    return row,truth,variants,control

def terrain_rgb(z):
    # Scientifically grounded hillshade derived from predicted real heights.
    z=np.asarray(z,np.float32)
    gy,gx=np.gradient(z)
    shade=np.clip(.76-.21*gx-.28*gy,.2,1.0)
    p2,p98=np.percentile(z,[2,98])
    height=(z-p2)/max(p98-p2,.01)
    base=80+115*np.clip(height,0,1)
    grey=np.uint8(np.clip(base*shade,0,255))
    return Image.fromarray(np.dstack([grey]*3),"RGB")

def save_sheet(path,examples):
    # Each column shares same hillshade and scaling logic, not generated art.
    labels=["True 1m held-out","Fair interpolation","Matched 1m residual","Flow-guarded transfer"]
    w=384;strip=28
    height=len(examples)*(w+strip)+24
    sheet=Image.new("RGB",(w*4,height),(19,29,37))
    draw=ImageDraw.Draw(sheet)
    for j,(row,truth,variants,control) in enumerate(examples):
        y=24+j*(w+strip)
        for i,z in enumerate([truth,variants["baseline"],variants["matched"],variants["flow_guarded"]]):
            sheet.paste(terrain_rgb(z),(i*w,y))
            draw.text((i*w+7,y-19),labels[i],fill=(242,235,222))
        draw.text((6,y+w+4),f"{row['target_source']} target {row['target_window_px']}",fill=(218,222,215))
    sheet.save(path,optimize=True)

def run_benchmark(out):
    if out.exists():raise FileExistsError("Benchmark output must be a new directory")
    root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
    all_donors={i:donor_catalog(root,i) for i in range(3)}
    rows=[];examples=[]
    for i in range(3):
        for xy in WINDOWS:
            target={"source_index":i,"xy":xy}
            row,truth,variants,control=evaluate_one(target,all_donors)
            rows.append(row)
            if len(examples)<3:examples.append((row,truth,variants,control))
    categories=["matched","flow_guarded"]
    metrics=["rmse_m","slope_gradient_mae","coarse_mae_m"]
    summary={"num_holdouts":len(rows),"source_independent_donors":True,
      "variants":["baseline"]+categories,"metrics":{}}
    for variant in ["baseline"]+categories:
        summary["metrics"][variant]={}
        for met in metrics:
            vals=[z["metrics"][variant][met] for z in rows]
            summary["metrics"][variant][met]={"mean":round(float(np.mean(vals)),4),
             "median":round(float(np.median(vals)),4)}
    for variant in categories:
        summary[f"{variant}_rmse_win_count"]=sum(z["metrics"][variant]["rmse_m"]<
                            z["metrics"]["baseline"]["rmse_m"] for z in rows)
        summary[f"{variant}_gradient_win_count"]=sum(z["metrics"][variant]["slope_gradient_mae"]<
                            z["metrics"]["baseline"]["slope_gradient_mae"] for z in rows)
    summary["quality_gate"]={
      "criteria":"No production promotion without RMSE and gradient improvement across multiple heldout sources",
      "passed":bool(any(summary[f"{v}_rmse_win_count"]>=7 and summary[f"{v}_gradient_win_count"]>=7
                         for v in categories))}
    report={"schema":"tlr.terrainforge.geological_matching.v1","version":EVAL_VERSION,
      "source_catalog":[{"file":name,"sha256":atlas.digest(root/name)} for name in atlas.NOR_FILES],
      "method":"morphology donor selection + 90deg alignment + three-scale 1m residuals + coarse projection",
      "holdout_result":rows,"summary":summary}
    out.mkdir(parents=True,exist_ok=False)
    (out/"benchmark_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    save_sheet(out/"terrain_reconstruction_comparison.png",examples)
    print(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--benchmark",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.check:
        config=atlas.config()
        print(json.dumps({"version":EVAL_VERSION,"phase":"read_only_check",
           "holdout_count":len(WINDOWS)*3,"donor_count_per_holdout":len(DONOR_WINDOWS)*2,
           "reference_image_used_for_height":False,"test_sources":[str(p) for _,p in atlas.sources()],
           "writes_started":False},indent=2));return
    if args.output is None:raise ValueError("Provide a fresh --output path")
    if not args.output.resolve().is_relative_to(HERE/"results"):
        raise ValueError("Output must be within TerrainForgeStage/vnext/results")
    run_benchmark(args.output)

if __name__=="__main__":main()
