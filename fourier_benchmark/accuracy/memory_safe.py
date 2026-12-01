"""Execution-only memory hygiene for mixed cuFFT grid sizes on Windows WDDM."""
import run, torch
from engine import images as kernel
import sys
sys.path.insert(0,str(run.HERE))

def limited(*args,**kw):
    torch.cuda.empty_cache()
    torch.backends.cuda.cufft_plan_cache.clear()
    return kernel(*args,**kw)

if __name__=='__main__':
    import json
    run.PROTOCOL=json.loads(json.dumps(run.PROTOCOL))
    run.images=limited
    run.run()
    from report import audit
    audit()
