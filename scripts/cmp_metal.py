import sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise.native import denoise_native
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
from make_dark_diag import darkest_patch
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float32)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
crop=R[sl].copy(); sc=float(np.percentile(crop.mean(2),99))+1e-8
def tm(x): return to_u8(np.clip(x/sc,0,1)**(1/2.2))
cpu=denoise_native(crop,luminance=50,color=50,gamma=2.2,white=sc,device='cpu',subsample=1)
gpu=denoise_native(crop,luminance=50,color=50,gamma=2.2,white=sc,device='metal')
write_png(OUT/"cmp_metal.png", hstack([upscale(tm(crop),3),upscale(tm(cpu),3),upscale(tm(gpu),3)]))
print("wrote cmp_metal [input | cpu exact | metal]")
