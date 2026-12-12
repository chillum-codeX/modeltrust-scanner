"""Streaming tensor statistics and small-matrix spectral analysis of paired LoRA factors."""
import hashlib
import json
import math
import re
from .report import Check, Finding

FLOAT = {"F16":"<f2","BF16":"<u2","F32":"<f4","F64":"<f8"}
PAIR = re.compile(r"^(.*)\.lora_([AB])(\..*weight)$")


def layout(f):
    # Called only on a structurally checked, stable file.
    f.seek(0)
    n = int.from_bytes(f.read(8),"little")
    if n > 16*1024**2:
        raise ValueError("analysis header budget")
    d = json.loads(f.read(n))
    d.pop("__metadata__",None)
    return 8+n,d


def values(np, data, dtype):
    raw = np.frombuffer(data,dtype=FLOAT[dtype])
    if dtype == "BF16":
        raw = (raw.astype("<u4") << 16).view("<f4")
    return raw.astype("float64")


def spectrum(np, a, b):
    # Non-zero singular values of B@A equal those of Rb@Ra.T.
    rb = np.linalg.qr(b,mode="r")
    ra = np.linalg.qr(a.T,mode="r")
    s = np.linalg.svd(rb@ra.T,compute_uv=False)
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite spectrum")
    if not s.size or s[0] == 0:
        return dict(rank=a.shape[0],top_energy=0.,effective_rank=0.,frobenius=0.)
    p = (s/s[0])**2
    p = p[p>0]/p.sum()
    normalized=s/s[0]
    centered=normalized-normalized.mean()
    variance=float(np.mean(centered**2))
    linear=normalized[normalized>0]/normalized.sum()
    return dict(rank=a.shape[0],top_energy=float(p[0]),
                peak_ratio=float(normalized.size/normalized.sum()),
                spectral_entropy=float(-np.dot(linear,np.log(linear))),
                spectral_kurtosis=float(np.mean(centered**4)/variance**2) if variance>1e-20 else 0.,
                effective_rank=float(np.exp(-np.dot(p,np.log(p)))),
                frobenius=float(np.linalg.norm(s)))


def inspect_weights(f, rec, issues):
    try:
        import numpy as np
    except ImportError:
        rec.checks.append(Check("numeric","unknown","Install the deep extra"))
        return
    start, header = layout(f)
    if len(header)>50000:
        rec.checks.append(Check("numeric","unknown","Tensor count exceeds analysis limit"))
        return
    rows = rec.analysis["tensors"] = {}
    pairs = {}
    count = bad = skipped = 0
    for name,t in header.items():
        off,end = t["data_offsets"]
        f.seek(start+off)
        remaining = end-off
        dt = t["dtype"]
        digest = hashlib.sha256()
        row = rows[name] = dict(shape=t["shape"],dtype=dt)
        match = PAIR.match(name)
        if match:
            pairs.setdefault((match[1],match[3]),{})[match[2]]=t
        peak = total = squares = 0.
        finite = zeros = nonfinite = 0
        if dt not in FLOAT:
            skipped += 1
        while remaining:
            data = f.read(min(remaining,2**20))
            if not data:
                raise ValueError("Truncated tensor")
            remaining -= len(data)
            digest.update(data)
            if dt not in FLOAT:
                continue
            x = values(np,data,dt)
            mask = np.isfinite(x)
            if not mask.all():
                nonfinite += int((~mask).sum())
                x = x[mask]
            if x.size:
                finite += x.size
                zeros += x.size - np.count_nonzero(x)
                peak = max(peak,float(np.max(np.abs(x))))
                with np.errstate(over="ignore",invalid="ignore"):
                    total += float(x.sum())
                    squares += float(np.sum(x*x))
        row["sha256"] = digest.hexdigest()
        if dt not in FLOAT:
            continue
        count += finite+nonfinite
        bad += nonfinite
        row.update(nonfinite=nonfinite,finite=finite)
        if nonfinite:
            issues.append(Finding("NONFINITE","medium",rec.path,"Inspect non-finite tensor values",f"{name[:200]} - {nonfinite} non-finite"))
        if finite:
            if not math.isfinite(total) or not math.isfinite(squares):
                skipped += 1
                issues.append(Finding("NUMERIC_RANGE","medium",rec.path,"Statistics exceed float64 range",name[:200]))
                continue
            rms = math.sqrt(squares/finite)
            row.update(mean=total/finite,rms=rms,abs_max=peak,zero_fraction=zeros/finite)
            if finite>=1024 and peak>100*rms:
                issues.append(Finding("LARGE_OUTLIER","medium",rec.path,"Peak exceeds 100 times tensor RMS. Check training and sparsity.",name[:200]))
    rec.checks.append(Check("numeric","unknown" if skipped else "pass",
                           f"{count} float values examined, {bad} non-finite, {skipped} tensor statistics unavailable"))
    if pairs:
        out = rec.analysis["lora"] = {}
        missed = 0
        budget = 128*1024**2
        for (module,suffix),parts in pairs.items():
            try:
                a,b = parts["A"],parts["B"]
                rank,width = a["shape"]
                height,r = b["shape"]
                cost = rank*(width+height)
                if rank!=r or not 0<rank<=256 or min(width,height)==0 or cost>4_000_000 or cost>budget:
                    raise ValueError("incompatible or large pair")
                budget -= cost
                def load(t):
                    left,right = t["data_offsets"]
                    f.seek(start+left)
                    return values(np,f.read(right-left),t["dtype"]).reshape(t["shape"])
                A,B = load(a),load(b)
                if not np.isfinite(A).all() or not np.isfinite(B).all() or max(abs(A).max(),abs(B).max())>1e100:
                    raise ValueError("invalid range")
                result = spectrum(np,A,B)
                out[module+suffix] = result
                if rank>=4 and min(width,height)>=rank and result["top_energy"]>.995:
                    issues.append(Finding("LORA_CONCENTRATION","medium",rec.path,
                                          "One direction carries over 99.5% of update energy. Compare with matched adapters.",module[:200]))
            except (KeyError,ValueError,np.linalg.LinAlgError):
                missed += 1
        rec.checks.append(Check("lora_spectrum","unknown" if missed else "pass",
                                f"{len(out)} unscaled factor pairs measured, {missed} unavailable"))


def compare(report, baseline):
    if baseline.decision in {"invalid","incomplete","block"}:
        report.checks.append(Check("reference","unknown","Reference did not complete static checks"))
        return
    old = {r.path:r for r in baseline.files}
    new = {r.path:r for r in report.files}
    changed = sorted(k for k in new.keys()&old.keys() if old[k].sha256!=new[k].sha256)
    diff = report.metadata["reference"] = dict(added=sorted(new.keys()-old.keys()),
            removed=sorted(old.keys()-new.keys()),changed=changed,
            baseline_digest=baseline.metadata.get("artifact_digest"))
    def flatten(records):
        tensors = {}
        for rec in records.values():
            for k,t in rec.analysis.get("tensors",{}).items():
                if k in tensors:
                    return None
                tensors[k]=t
        return tensors
    a,b = flatten(old),flatten(new)
    if a is None or b is None:
        report.checks.append(Check("reference","unknown","Ambiguous tensor names across files"))
        return
    if a or b:
        delta = {}
        for k in sorted(a.keys()&b.keys()):
            x,y = a[k],b[k]
            if x["shape"]!=y["shape"] or x["dtype"]!=y["dtype"]:
                delta[k]={"layout_changed":True}
            elif x["sha256"]!=y["sha256"]:
                delta[k]={"bytes_changed":True}
                if "rms" in y and "rms" in x:
                    delta[k].update(rms_before=x["rms"],rms_after=y["rms"])
        diff.update(tensors_changed=delta,tensors_added=sorted(b.keys()-a.keys()),
                    tensors_removed=sorted(a.keys()-b.keys()))
    if changed or diff["added"] or diff["removed"]:
        report.findings.append(Finding("REFERENCE_CHANGE","medium","repository",
                               "Review changes against the supplied baseline",
                               f"{len(changed)} modified, {len(diff['added'])} added, {len(diff['removed'])} removed"))
    report.checks.append(Check("reference","pass","Compared file inventory and available tensor fingerprints"))
