import os,sys,math; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise.io import read_exr
from radiance_denoise.wavelet import wavelet_denoise_channel
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
from make_dark_diag import darkest_patch
def ddenoise(img01, lum, col, lv=6):
    s3,s2,s6=math.sqrt(3),math.sqrt(2),math.sqrt(6)
    d0,d1,d2=img01[:,:,0],img01[:,:,1],img01[:,:,2]
    y=(d0+d1+d2)/s3; c1=(d0-d2)/s2; c2=(d0-2*d1+d2)/s6
    la=lum/100*3.0; ca=col/100*10.0
    yd=wavelet_denoise_channel(y,levels=lv,amount=la)
    c1d=wavelet_denoise_channel(c1,levels=lv,amount=ca); c2d=wavelet_denoise_channel(c2,levels=lv,amount=ca)
    r=yd/s3+c1d/s2+c2d/s6; g=yd/s3-2*c2d/s6; b=yd/s3-c1d/s2+c2d/s6
    return np.clip(np.stack([r,g,b],2),0,1)
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
scale=np.percentile(R[sl].mean(2),99)+1e-8
disp=np.clip(R[sl]/scale,0,1)**(1/2.2)   # EXACT input PNG to LR (display space)
cols=[upscale(to_u8(disp),3)]
for L in (15,30,50):
    cols.append(upscale(to_u8(ddenoise(disp,L,50)),3))
write_png(OUT/"cmp_display.png", hstack(cols))
print("wrote cmp_display [input(display PNG) | L15 | L30 | L50] all display-space (no VST)")
