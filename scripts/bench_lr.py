import sys,time; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise
rng=np.random.default_rng(0)
img=np.clip(rng.uniform(0,2,(1024,1024,3)).astype(np.float32),0,None)
denoise(img, method="lr", luminance=50, color=50)  # warmup
N=5; t=[]
for _ in range(N):
    s=time.perf_counter(); denoise(img, method="lr", luminance=50, color=50); t.append(time.perf_counter()-s)
t=np.array(t)*1000
print(f"1024x1024x3  method=lr  min={t.min():.0f}ms  median={np.median(t):.0f}ms  mean={t.mean():.0f}ms (n={N})")
