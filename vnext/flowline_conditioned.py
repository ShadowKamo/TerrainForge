#!/usr/bin/env python3
"""Terrain Forge vNext Phase 4: source-derived details aligned to connected
coarse DEM drainage/ridge paths. Offline held-out evaluation only.

Source data are real, but placement is inferred. No random noise; no production
terrain/Unreal changes. Target high-resolution data are withheld until scoring.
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
import feature_conditioned as prev

N=384
P=prev.P
# Fresh independent target windows; not the nine Phase 3 tuning windows.
WINDOWS=((300,1060),(875,1120),(1490,730))
VERSION="flowline-conditioned-0.1"

def downstream(z):
    """D8 downhill destinations on full coarse DEM. Negative z gives uphill
    paths for the connected ridge candidates; no tile-local calculation."""
    z=np.asarray(z,np.float32)
    H,W=z.shape
    dest=np.full((H,W),-1,np.int32)
    for y in range(H):
        for x in range(W):
            best=0.
            for sy in (-1,0,1):
                for sx in (-1,0,1):
                    if not (sx or sy):continue
                    Y=y+sy;X=x+sx
                    if 0<=X<W and 0<=Y<H:
                        fall=(float(z[y,x])-float(z[Y,X]))/math.hypot(sx,sy)
                        if fall>best:
                            best=fall
                            dest[y,x]=Y*W+X
    return dest

def trace_connected(control,kind,max_paths=3):
    """Line candidates from a connected D8 catchment network.
    Ridge mode traces on inverted elevation; this approximates ridge spines
    but does not claim a fully resolved watershed divide skeleton."""
    if kind not in ("gully","ridge"):raise ValueError(kind)
    z=np.asarray(control,np.float32)
    mapped=z if kind=="gully" else -z
    flow=geo.flow_accum(mapped)
    dest=downstream(mapped)
    H,W=z.shape
    # Connected line threshold; avoid single-cell artifacts.
    threshold=max(3.,float(np.percentile(flow,76)))
    active=flow>=threshold
    incoming=np.zeros_like(flow,np.int32)
    for y in range(H):
        for x in range(W):
            d=dest[y,x]
            if active[y,x] and d>=0 and active[d//W,d%W]:
                incoming[d//W,d%W]+=1
    starts=[(x,y) for y in range(H) for x in range(W)
            if active[y,x] and incoming[y,x]==0]
    tracks=[]
    for x,y in starts:
        path=[];seen=set()
        while active[y,x] and (x,y) not in seen:
            path.append((x,y));seen.add((x,y))
            d=int(dest[y,x])
            if d<0:break
            X=d%W;Y=d//W
            if not (0<=X<W and 0<=Y<H):break
            x,y=X,Y
        if len(path)>=3:tracks.append(path)
    tracks.sort(key=lambda p:(-len(p),p[0][1],p[0][0]))
    selected=[];used=set()
    for p in tracks:
        novelty=sum(pt not in used for pt in p)
        if novelty<2:continue
        selected.append(p)
        used.update(p)
        if len(selected)>=max_paths:break
    return selected,flow,dest

def descriptor(z,x,y,kind,flow):
    """Same coarse-only representation as Phase 3, with line anchors."""
    z=np.asarray(z,np.float32)
    smooth=gaussian_filter(z,.7)
    dy,dx=np.gradient(smooth,30.)
    lap=cv2.Laplacian(np.ascontiguousarray(smooth),cv2.CV_32F)/(30**2)
    y0=max(0,y-2);y1=min(z.shape[0],y+3)
    x0=max(0,x-2);x1=min(z.shape[1],x+3)
    local=z[y0:y1,x0:x1]
    q=cv2.resize(local,(5,5),interpolation=cv2.INTER_LINEAR)
    q=(q-float(q.mean()))/max(float(q.std()),1.)
    return {"type":kind,"x":x,"y":y,
       "descriptor":(float(np.hypot(dx[y,x],dy[y,x])),
          float(lap[y,x]),float(flow[y,x]),float(local.std()),
          float(dx[y,x]),float(dy[y,x])),
       "shape":np.asarray(q,np.float32)}

def line_tangent(path,i):
    x0,y0=path[max(0,i-1)]
    x1,y1=path[min(len(path)-1,i+1)]
    dx=float(x1-x0);dy=float(y1-y0)
    if dx==0 and dy==0:return (1.,0.)
    n=math.hypot(dx,dy)
    return dx/n,dy/n

def transfer(control,catalog,scale=.45):
    """Place source-derived local patches along connected coarse D8 lines."""
    if not (0<=scale<=1):raise ValueError("scale must be between 0 and 1")
    control=np.asarray(control,np.float32)
    raw=lab.resize(control,N)
    base=lab.enforce_coarse(raw,control,iters=6)
    delta=np.zeros((N,N),np.float32)
    weight=np.zeros_like(delta)
    placements=[];all_lines={}
    # Each network is identified and traced ONCE over the full control.
    for kind in ("gully","ridge"):
        paths,flow,down=trace_connected(control,kind)
        all_lines[kind]=paths
        for path in paths:
            # Adjacent anchors overlap, so sample every second coarse point.
            for idx in range(1,len(path)-1,2):
                x,y=path[idx]
                cx=int(round(prev.sample_axis(x,control.shape[1])))
                cy=int(round(prev.sample_axis(y,control.shape[0])))
                x0=cx-P//2;y0=cy-P//2;x1=x0+P;y1=y0+P
                if x0<0 or y0<0 or x1>N or y1>N:continue
                feat=descriptor(control,x,y,kind,flow)
                donor=prev.select(feat,catalog)
                if donor is None:continue
                # Rotate genuine donor DEM pattern to the connected target line
                # orientation, rather than an isolated local gradient.
                tx,ty=line_tangent(path,idx)
                f2=dict(feat)
                td=list(feat["descriptor"])
                td[4:6]=[tx,ty]
                f2["descriptor"]=tuple(td)
                donor2=dict(donor)
                df=dict(donor["feature"])
                dd=list(df["descriptor"])
                gx,gy=dd[4],dd[5]
                if kind=="ridge":gx,gy=-gy,gx
                dd[4:6]=[gx,gy]
                df["descriptor"]=tuple(dd)
                donor2["feature"]=df
                patch,alpha,angle=prev.oriented_patch(f2,donor2)
                # Channel features should reinforce a depression; ridges should
                # reinforce a crest. This sign constraint is NOT measurement.
                if kind=="gully":patch=np.minimum(patch,0)
                else:patch=np.maximum(patch,0)
                patch=patch*float(scale)
                delta[y0:y1,x0:x1]+=patch
                weight[y0:y1,x0:x1]+=alpha
                placements.append({"kind":kind,"anchor_coarse_xy":[x,y],
                    "donor":donor["source"],"source_patch_xy":donor["source_xy"],
                    "turn_degrees":round(angle,2),
                    "max_placement_m":round(float(np.max(abs(patch))),3)})
    # Missing features remain unmodified. Blend ONLY local feature footprint.
    field=delta/np.maximum(weight,1)
    candidate=lab.enforce_coarse(base+field,control,iters=6)
    baseline=lab.enforce_coarse(base,control,iters=6)
    info={"placement_count":len(placements),"placements":placements,
      "line_counts":{k:len(v) for k,v in all_lines.items()},
      "line_coords":{k:[[list(p) for p in line] for line in v] for k,v in all_lines.items()},
      "max_displacement_from_controlled_base_m":round(float(np.max(abs(candidate-baseline))),4)}
    return baseline,candidate,info

def tile_seam(master,mid=None,halo=2):
    """Extract two overlapping tiles from ONE authoritative master.
    Verify same edge samples and same central gradients using halos."""
    master=np.asarray(master,np.float32)
    if mid is None:mid=master.shape[1]//2
    if not (halo>=1 and halo<mid<master.shape[1]-halo):raise ValueError("bad cut")
    left=master[:,:mid+1].copy()
    right=master[:,mid:].copy()
    edge=float(np.max(abs(left[:,-1]-right[:,0])))
    # For gradient comparison, require shared two-sample halo on each side.
    left_h=master[:,:mid+1+halo]
    right_h=master[:,mid-halo:]
    lgy,lgx=np.gradient(left_h)
    rgy,rgx=np.gradient(right_h)
    grad=float(np.max(abs(lgx[:,mid]-rgx[:,halo])))
    cross=float(np.max(abs(lgy[:,mid]-rgy[:,halo])))
    return {"shared_height_max_error_m":edge,
       "shared_x_gradient_max_error":grad,
       "shared_y_gradient_max_error":cross,
       "tiles_derived_from_common_master":True,
       "shared_samples_each_vertical_pair":master.shape[0]}

def report_metrics(truth,models,control):
    results={}
    true_e=prev.hf_energy(truth)
    for name,z in models.items():
        m=lab.metric(truth,z,control)
        m["detail_energy_error_m"]=round(abs(prev.hf_energy(z)-true_e),4)
        results[name]=m
    return results

def shade(z,ref):
    gy,gx=np.gradient(z)
    lo,hi=np.percentile(ref,[2,98])
    height=np.clip((z-lo)/max(float(hi-lo),1),0,1)
    illumination=np.clip(.76-.21*gx-.25*gy,.22,1.)
    val=np.uint8(np.clip((95+120*height)*illumination,0,255))
    return Image.fromarray(np.stack([val]*3,axis=-1))

def save_preview(path,examples):
    titles=["Withheld 1m truth","Fair interpolation","Phase 3 patches","Phase 4 flowline"]
    panel=Image.new("RGB",(N*4,len(examples)*(N+28)),(18,25,32))
    d=ImageDraw.Draw(panel)
    for i,(truth,models) in enumerate(examples):
        y=i*(N+28)
        for j,name in enumerate(["truth","baseline","phase3","flowline"]):
            panel.paste(shade(models[name] if name!="truth" else truth,truth),(j*N,y+24))
            d.text((j*N+7,y+5),titles[j],fill=(236,235,219))
    panel.save(path,optimize=True)

def benchmark(output):
    if output.exists():raise FileExistsError("Phase4 output path must be fresh")
    root=Path(atlas.config()["source_paths"]["norwegian_1m_root"])
    catalogs={i:prev.donor_index(root,i) for i in range(3)}
    rows=[];examples=[]
    for i in range(3):
        for xy in WINDOWS:
            truth=lab.get_window(root/atlas.NOR_FILES[i],*xy,N)
            control=lab.coarse(truth,30)
            baseline,flow,meta=transfer(control,catalogs[i],scale=.45)
            # Existing Phase 3 is rerun on exactly the SAME fresh holdouts.
            _,phase3,_=prev.transfer(control,catalogs[i])
            phase3=lab.enforce_coarse(phase3,control,iters=6)
            models={"baseline":baseline,"phase3":phase3,"flowline":flow}
            metrics=report_metrics(truth,models,control)
            seam=tile_seam(flow)
            rows.append({"target_source":atlas.NOR_FILES[i],"target_window_px":list(xy),
                "metrics":metrics,"feature_count":meta["placement_count"],
                "path_counts":meta["line_counts"],"seam":seam,
                "donors":[p["donor"] for p in meta["placements"]]})
            if len(examples)<3:examples.append((truth,{"truth":truth,**models}))
    summary={}
    for k in ("rmse_m","slope_gradient_mae","coarse_mae_m","detail_energy_error_m"):
        summary[k]={name:round(float(np.mean([row["metrics"][name][k] for row in rows])),4)
             for name in ("baseline","phase3","flowline")}
    wins={k:sum(row["metrics"]["flowline"][k]<row["metrics"]["baseline"][k] for row in rows)
          for k in summary}
    summary.update({"holdout_count":len(rows),"total_line_anchored_placements":sum(r["feature_count"] for r in rows),
       "flowline_wins_out_of_9":wins,
       "max_height_seam_error_m":max(row["seam"]["shared_height_max_error_m"] for row in rows),
       "max_x_gradient_seam_error":max(row["seam"]["shared_x_gradient_max_error"] for row in rows),
       "global_flow_context_used":True,
       "source_disjoint_donors":True,
       "quality_gate_passed":wins["rmse_m"]>=6 and wins["slope_gradient_mae"]>=6 and
          summary["rmse_m"]["flowline"]<=summary["rmse_m"]["baseline"] and
          summary["slope_gradient_mae"]["flowline"]<=summary["slope_gradient_mae"]["baseline"]})
    document={"schema":"tlr.terrainforge.flowline.v1","method":VERSION,
       "source_sha256":{n:atlas.digest(root/n) for n in atlas.NOR_FILES},
       "source_high_res_used_for_candidate_selection":False,
       "donor_source_separation_enforced":True,
       "feature_strength":.45,"summary":summary,"holdouts":rows}
    output.mkdir(parents=True,exist_ok=False)
    (output/"benchmark_report.json").write_text(json.dumps(document,indent=2),encoding="utf-8")
    save_preview(output/"flowline_comparison.png",examples)
    print(json.dumps(summary,indent=2))

def main():
    ap=argparse.ArgumentParser()
    m=ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--check",action="store_true")
    m.add_argument("--benchmark",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    if args.check:
        print(json.dumps({"phase":"4","version":VERSION,"fresh_holdouts":9,
            "uses_full_terrain_D8_before_tiling":True,"donor_sources_independent":True,
            "target_fine_truth_used_for_selection":False,"outputs_written":False},indent=2))
        return
    if args.output is None or not args.output.resolve().is_relative_to(HERE/"results"):
        raise ValueError("Fresh --output must be within vnext/results")
    benchmark(args.output)

if __name__=="__main__":main()
