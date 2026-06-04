import os,sys,math; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from radiance_denoise.vst import gat_forward, gat_inverse
from radiance_denoise.filters import guided_filter, guided_self
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png
from make_dark_diag import darkest_patch
S3,S2,S6=math.sqrt(3),math.sqrt(2),math.sqrt(6)
def edgeaware(R,m,lum_eps,col_eps,lum_r=2,col_r=8):
    d0=gat_forward(R[:,:,0],float(m.a[0]),float(m.b[0])); d1=gat_forward(R[:,:,1],float(m.a[1]),float(m.b[1])); d2=gat_forward(R[:,:,2],float(m.a[2]),float(m.b[2]))
    y=(d0+d1+d2)/S3; c1=(d0-d2)/S2; c2=(d0-2*d1+d2)/S6
    yd=guided_self(y,lum_r,lum_eps)
    c1d=guided_filter(yd,c1,col_r,col_eps); c2d=guided_filter(yd,c2,col_r,col_eps)
    r=yd/S3+c1d/S2+c2d/S6; g=yd/S3-2*c2d/S6; b=yd/S3-c1d/S2+c2d/S6
    return np.stack([np.clip(gat_inverse(v,float(m.a[i]),float(m.b[i])),0,None) for i,v in enumerate([r,g,b])],2)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64); m=estimate_noise(R)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps)); sc=np.percentile(R[sl].mean(2),99)+1e-8
old=denoise(R,model=m,method="lr",luminance=20,color=50)
ea1=edgeaware(R,m,lum_eps=0.6,col_eps=6.0); ea2=edgeaware(R,m,lum_eps=1.2,col_eps=10.0)
write_png(OUT/"cmp_edgeaware.png", hstack([upscale(tonemap(x[sl],sc),3) for x in (R,old,ea1,ea2)]))
print("wrote cmp_edgeaware [input | old garrote L20 | edge-aware gentle | edge-aware strong]")
