import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch

def restore_black(D, R, plo=1.0, taper=4.0):
    out=np.clip(D,0.0,None).copy()
    for c in range(3):
        bi=np.percentile(R[:,:,c],plo); bo=np.percentile(out[:,:,c],plo); lift=bo-bi
        if lift<=1e-9: continue
        x=out[:,:,c]; hi=bo+taper*lift
        w=np.clip((hi-x)/(hi-bo+1e-9),0.0,1.0)
        out[:,:,c]=np.clip(x-lift*w,0.0,None)
    return out

os.makedirs(OUT,exist_ok=True)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
m=estimate_noise(R)
D=denoise(R,model=m,method="colored",strength=0.5,decorrelate=True)
Dbp=restore_black(D,R)
print("black p1 (input / denoise / +blackpoint):")
for c in range(3):
    print(f" ch{c}: {np.percentile(R[:,:,c],1):.5f} / {np.percentile(D[:,:,c],1):.5f} / {np.percentile(Dbp[:,:,c],1):.5f}   min {D[:,:,c].min():.4f}->{Dbp[:,:,c].min():.4f}")
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
scale=np.percentile(R[sl].mean(2),99)+1e-8; k=3
write_png(OUT/"cmp_dscf_blackpoint.png", hstack([upscale(tonemap(x[sl],scale),k) for x in (R,D,Dbp)]))
scale2=np.percentile(R.mean(2),99.5)+1e-8
write_png(OUT/"cmp_dscf_blackpoint_full.png", hstack([tonemap(x,scale2) for x in (R,D,Dbp)]))
print("panels: crop [noisy|denoise@0.5|+blackpoint], full [same]")
