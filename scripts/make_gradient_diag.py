import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from radiance_denoise.filters import box_filter
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
def clampneg(x): return np.clip(x,0.0,None)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
m=estimate_noise(R)
full=clampneg(denoise(R,model=m,method="colored",strength=0.5,decorrelate=True))
plain=clampneg(denoise(R,model=m,method="colored",strength=0.5,decorrelate=True,adaptive=False,coherence_gain=0.0,shadow_floor=1.0))
guided=clampneg(denoise(R,model=m,method="vst",strength=1.2))
ps=150; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
# gradient mottle proxy: low-freq deviation in a smooth sub-block (residual vs heavily blurred)
def mottle(x):
    l=x[sl][:,:,:3].mean(2); lf=l-box_filter(box_filter(l,2),2); return float(box_filter(l-box_filter(l,8),0).std())
def lowfreq_rough(x):
    l=x[sl][:,:,:3].mean(2); base=box_filter(l,8); return float((l-base).std())  # texture+mottle
for nm,x in [("input",R),("full",full),("plain",plain),("guided",guided)]:
    print(f" {nm:8s} mid-freq rough(smooth-region)={lowfreq_rough(x):.5f}")
scale=np.percentile(R[sl].mean(2),99)+1e-8; k=3
write_png(OUT/"cmp_gradient.png", hstack([upscale(tonemap(x[sl],scale),k) for x in (R,full,plain,guided)]))
print("panel: [input | full | plain(uniform) | guided]")
