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
ex=denoise_native(crop,luminance=50,color=50,white=sc,device='metal',subsample=1)
f4=denoise_native(crop,luminance=50,color=50,white=sc,device='metal',subsample=4)
write_png(OUT/"cmp_metal_fast.png", hstack([upscale(tm(crop),3),upscale(tm(ex),3),upscale(tm(f4),3)]))
print('real-image metal s4 vs s1 rel', f'{np.abs(f4.astype(float)-ex.astype(float)).mean()/(np.abs(ex).mean()+1e-9):.2e}')
print("wrote cmp_metal_fast [input | metal exact | metal s=4]")
