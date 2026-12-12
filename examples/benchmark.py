"""Synthetic detector controls and repeated end-to-end timings, no network."""
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from demo import save
from modeltrust import ScanOptions, Scanner


def run():
    rng=np.random.default_rng(5903)
    scanner=Scanner(ScanOptions(mode="deep",antivirus=False,modelscan=False))
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        path=root/"model.safetensors"
        tally={}
        for category in ("ordinary","concentrated","nonfinite"):
            outcomes=[]
            for i in range(24):
                rank=(4,8,16)[i%3]
                a=rng.normal(size=(rank,96))
                b=rng.normal(size=(112,rank))
                if category=="concentrated":
                    b[:,1:]=0.
                if category=="nonfinite":
                    a[0,0]=float("inf")
                save(path,{"x.lora_A.weight":a,"x.lora_B.weight":b})
                result=scanner.scan(path)
                outcomes.append({f.id for f in result.findings})
            tally[category]=dict(cases=len(outcomes),
                concentration_flags=sum("LORA_CONCENTRATION" in x for x in outcomes),
                nonfinite_flags=sum("NONFINITE" in x for x in outcomes))
        save(path,{"projection":rng.normal(size=(4096,4096)).astype("float32")})
        times={}
        for mode in ("fast","deep","deep_cached"):
            s=Scanner(ScanOptions(mode=mode.split("_")[0],antivirus=False,modelscan=False,
                    cache=str(root/"cache") if mode=="deep_cached" else None))
            durations=[]
            for i in range(4):
                t=perf_counter()
                r=s.scan(path)
                dt=perf_counter()-t
                if r.decision!="pass_in_scope":
                    raise RuntimeError(r.decision)
                if i:
                    durations.append(dt)
            times[mode]=dict(median_mib_s=round(path.stat().st_size/2**20/statistics.median(durations),1),
                             seconds=[round(x,5) for x in durations])
        return dict(platform=platform.machine(),python=platform.python_version(),numpy=np.__version__,
                scope="Synthetic 64 MiB float32 file, warm filesystem, three timed runs per setting. External engines disabled.",
                controls="Synthetic numeric anomalies only. No malware, no trained backdoors, no estimates of real detection accuracy.",
                observations=tally,timing=times)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
