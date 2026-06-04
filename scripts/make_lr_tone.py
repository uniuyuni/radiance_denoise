import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
from make_dark_diag import darkest_patch
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64); m=estimate_noise(R)
lr=denoise(R,model=m,method="lr",luminance=20,color=50)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
sc=np.percentile(R[sl].mean(2),99)+1e-8
def flat(x):
    g=np.clip(x[sl]/sc,0,1)**(1/2.2); return upscale(to_u8(g),3)
def rich(x):  # LR-ish: deeper black + more contrast
    g=np.clip(x[sl]/sc,0,1)**(1/2.2)
    g=np.clip((g-0.12)/(1-0.12),0,1)        # black point
    g=np.clip((g-0.5)*1.35+0.5,0,1)         # contrast
    return upscale(to_u8(g),3)
write_png(OUT/"cmp_lr_tone.png", hstack([flat(R),flat(lr),rich(lr)]))
print("wrote cmp_lr_tone [input(flat) | L20(flat) | L20(rich/LR-ish tone)]")
