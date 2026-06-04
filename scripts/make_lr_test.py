import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
m=estimate_noise(R)
lr=denoise(R,model=m,method="lr",luminance=50,color=50)
print("min",round(float(lr.min()),5),"blackp1 in/out",[(round(np.percentile(R[:,:,c],1),4),round(np.percentile(lr[:,:,c],1),4)) for c in range(3)])
scale=np.percentile(R.mean(2),99.5)+1e-8
write_png(OUT/"cmp_lr_full.png", hstack([tonemap(R,scale),tonemap(lr,scale)]))
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps)); sc2=np.percentile(R[sl].mean(2),99)+1e-8
write_png(OUT/"cmp_lr_crop.png", hstack([upscale(tonemap(R[sl],sc2),3),upscale(tonemap(lr[sl],sc2),3)]))
print("wrote cmp_lr_full / cmp_lr_crop")
