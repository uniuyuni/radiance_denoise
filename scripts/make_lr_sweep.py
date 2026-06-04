import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from radiance_denoise.filters import box_filter
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64); m=estimate_noise(R)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps)); sc=np.percentile(R[sl].mean(2),99)+1e-8
outs=[("input",R)]
for L in (20,35,50):
    d=denoise(R,model=m,method="lr",luminance=L,color=50); outs.append((f"L{L}",d))
    l=d[sl].mean(2); hp=l-box_filter(l,3)
    print(f" L{L}: blackp1={np.percentile(d[:,:,0],1):.4f} detail+grain(hp.std)={hp.std():.5f}")
li=R[sl].mean(2); print(f" input detail+grain={ (li-box_filter(li,3)).std():.5f}")
write_png(OUT/"cmp_lr_sweep.png", hstack([upscale(tonemap(x[sl],sc),3) for _,x in outs]))
print("wrote cmp_lr_sweep [input|L20|L35|L50]")
