import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from radiance_denoise.filters import box_filter
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
def gentle(R,m,s): return np.clip(denoise(R,model=m,method="colored",strength=s,decorrelate=True,adaptive=False,coherence_gain=0.0,shadow_floor=1.0),0.0,None)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
m=estimate_noise(R)
ps=150; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
def stats(x):
    l=x[sl][:,:,:3].mean(2); resid=l-box_filter(l,8)
    return resid.std(), x[sl].min(), np.percentile(x[sl][:,:,:3].mean(2),1)
outs={"input":R}
for s in (0.15,0.25,0.35,0.5): outs[f"@{s}"]=gentle(R,m,s)
for nm,x in outs.items():
    r,mn,p1=stats(x); print(f" {nm:7s} resid(noise+detail)={r:.5f} min={mn:.4f} darkp1={p1:.5f}")
scale=np.percentile(R[sl].mean(2),99)+1e-8; k=3
write_png(OUT/"cmp_gentle.png", hstack([upscale(tonemap(outs[n][sl],scale),k) for n in ["input","@0.15","@0.25","@0.35"]]))
print("panel: [input | @0.15 | @0.25 | @0.35]")
