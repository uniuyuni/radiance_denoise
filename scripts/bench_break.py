import sys,time; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise.filters import guided_self, guided_filter, box_filter
def t(fn,n=5):
    fn(); a=[]
    for _ in range(n):
        s=time.perf_counter(); fn(); a.append(time.perf_counter()-s)
    return min(a)*1000
H=W=1024
g64=np.random.default_rng(0).uniform(0,1,(H,W)).astype(np.float64)
g32=g64.astype(np.float32)
print(f"box_filter r=2 f64 : {t(lambda:box_filter(g64,2)):.0f} ms")
print(f"box_filter r=8 f64 : {t(lambda:box_filter(g64,8)):.0f} ms")
print(f"guided_self r=2 f64: {t(lambda:guided_self(g64,2,1e-3)):.0f} ms  (luma; 6 box)")
print(f"guided r=8 f64     : {t(lambda:guided_filter(g64,g64,8,1e-2)):.0f} ms  (chroma x2)")
# how many box-filter passes total in one denoise_perceptual call:
print("passes ~= 6(luma) + 6+6(chroma) + atrous(1 lvl) ~ 18-20 box on 1Mpx float64")
