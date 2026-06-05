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
imgs=[tm(crop)]
for s in (1,4,8):
    imgs.append(tm(denoise_native(crop,luminance=50,color=50,gamma=2.2,white=sc,device='cpu',subsample=s)))
write_png(OUT/"cmp_subsample.png", hstack([upscale(x,3) for x in imgs]))
# numeric: difference s4/s8 vs s1
ref=denoise_native(crop,white=sc,device='cpu',subsample=1)
for s in (4,8):
    d=denoise_native(crop,white=sc,device='cpu',subsample=s)
    rel=np.abs(d-ref).mean()/(np.abs(ref).mean()+1e-9)
    print(f's={s} vs s=1: rel mean diff {rel:.2e}, max {float(np.abs(d-ref).max()):.4f}')
print("wrote cmp_subsample [input | s=1 | s=4 | s=8]")
