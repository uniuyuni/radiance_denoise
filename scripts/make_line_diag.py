import os,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise
from radiance_denoise.io import read_exr
from radiance_denoise.filters import box_filter
from make_comparison import DATA, OUT, hstack, to_u8, upscale, write_png
R=read_exr(DATA/"dscf0009_crop512.exr")[:,:,:3].astype(np.float64)
m=estimate_noise(R)
def D(dec): return np.clip(denoise(R,model=m,method="colored",strength=0.2,decorrelate=dec,adaptive=False,coherence_gain=0,shadow_floor=1.0),0,None)
def blur(img,r):
    o=img.copy()
    for c in range(3):
        z=o[:,:,c]
        for _ in range(2): z=box_filter(z,r)
        o[:,:,c]=z
    return o
dd=D(True); nd=D(False); bl=blur(R,3)
# darkest block region (with context)
lum=R.mean(2); B=96; best=None
for y in range(0,R.shape[0]-B,16):
  for x in range(0,R.shape[1]-B,16):
    mn=lum[y:y+B,x:x+B].mean()
    if best is None or mn<best[0]: best=(mn,y,x)
_,y,x=best; ps=140; y0=max(0,y-20); x0=max(0,x-20); sl=(slice(y0,y0+ps),slice(x0,x0+ps))
# strong shadow lift to expose lines
def lift(img):
    l=img[sl][:,:,:3].mean(2); sc=np.percentile(l,70)+1e-8
    g=np.clip(l/sc,0,1)**(1/2.6); return upscale(to_u8(np.repeat(g[:,:,None],3,2)),3)
write_png(OUT/"cmp_line.png", hstack([lift(R),lift(dd),lift(nd),lift(bl)]))
print("panel(deep-shadow, strong lift): [input | gentle+decorr | gentle+noDecorr | box-blur]")
