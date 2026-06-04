import os,sys,math; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise.io import read_exr
from radiance_denoise.filters import guided_filter, guided_self
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
from make_dark_diag import darkest_patch
S3,S2,S6=math.sqrt(3),math.sqrt(2),math.sqrt(6)
def pdenoise(disp, lum_eps, col_eps, lum_r=2, col_r=8):
    d0,d1,d2=disp[:,:,0],disp[:,:,1],disp[:,:,2]
    y=(d0+d1+d2)/S3; c1=(d0-d2)/S2; c2=(d0-2*d1+d2)/S6
    yd=guided_self(y,lum_r,lum_eps)
    c1d=guided_filter(yd,c1,col_r,col_eps); c2d=guided_filter(yd,c2,col_r,col_eps)
    r=yd/S3+c1d/S2+c2d/S6; g=yd/S3-2*c2d/S6; b=yd/S3-c1d/S2+c2d/S6
    return np.clip(np.stack([r,g,b],2),0,1)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps)); sc=np.percentile(R[sl].mean(2),99)+1e-8
disp=np.clip(R[sl]/sc,0,1)**(1/2.2)              # perceptual (= what LR was fed)
g1=pdenoise(disp,lum_eps=0.0006,col_eps=0.006)
g2=pdenoise(disp,lum_eps=0.0015,col_eps=0.015)
write_png(OUT/"cmp_perceptual.png", hstack([upscale(to_u8(x),3) for x in (disp,g1,g2)]))
print("wrote cmp_perceptual [input(perceptual) | gentle | strong]")
