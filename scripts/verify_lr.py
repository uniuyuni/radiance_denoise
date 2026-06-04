import sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise
from radiance_denoise.io import read_exr
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
from make_dark_diag import darkest_patch
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float32)
ps=160; y0,x0=darkest_patch(R.mean(2),ps); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
crop=R[sl].copy(); sc=float(np.percentile(crop.mean(2),99))+1e-8
# linear in -> linear out, denoise in perceptual space tuned to this display (gamma 2.2, white=sc)
out=denoise(crop, method="lr", luminance=50, color=50, gamma=2.2, white=sc)
print("dtype",out.dtype,"shape",out.shape,"finite",np.isfinite(out).all(),
      "neg",int((out<0).sum()),"min",float(out.min()),"max",float(out.max()))
def tm(x): return to_u8(np.clip(x/sc,0,1)**(1/2.2))
write_png(OUT/"cmp_lr_final.png", hstack([upscale(tm(crop),3), upscale(tm(out),3)]))
print("wrote cmp_lr_final [input | denoise(method=lr) linear->tonemap]")
