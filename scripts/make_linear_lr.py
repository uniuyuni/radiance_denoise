import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
def restore_black(D,R,plo=1.0,taper=4.0):
    out=np.clip(D,0,None).copy()
    for c in range(3):
        bi=np.percentile(R[:,:,c],plo); bo=np.percentile(out[:,:,c],plo); lift=bo-bi
        if lift<=1e-9: continue
        x=out[:,:,c]; hi=bo+taper*lift; w=np.clip((hi-x)/(hi-bo+1e-9),0,1)
        out[:,:,c]=np.clip(x-lift*w,0,None)
    return out
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64); m=estimate_noise(R)
L20=denoise(R,model=m,method="lr",luminance=20,color=50)
L20bp=restore_black(L20,R)
L30bp=restore_black(denoise(R,model=m,method="lr",luminance=30,color=50),R)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps)); sc=np.percentile(R[sl].mean(2),99)+1e-8
write_png(OUT/"cmp_linlr.png", hstack([upscale(tonemap(x[sl],sc),3) for x in (R,L20,L20bp,L30bp)]))
for nm,x in [("L20",L20),("L20bp",L20bp),("L30bp",L30bp)]:
    print(f" {nm}: blackp1={np.percentile(x[:,:,0],1):.4f}")
print("wrote cmp_linlr [input | L20 | L20+blackpoint | L30+blackpoint] (linear denoise -> tonemap)")
