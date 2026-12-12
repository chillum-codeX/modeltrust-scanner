"""Optional, layout-specific LoRA triage. Profiles contain numbers only."""
import hashlib
import json
import math
from pathlib import Path

from .report import Check, Finding

# Trusted operator selects the base. Shapes constrain applicability but do not
# identify the training model or publisher.
BASES = {"gemma-2-2b":"google/gemma-2-2b",
         "llama-3.2-3b":"meta-llama/Llama-3.2-3B-Instruct",
         "qwen2.5-3b":"Qwen/Qwen2.5-3B"}
METRICS = ("log_rms","top_energy","log_effective_rank","peak_ratio",
           "spectral_entropy","spectral_kurtosis")
PROJECTIONS = ("q","k","v","o")
FEATURES = [p+"."+m for p in PROJECTIONS for m in METRICS]


def extract(analysis):
    """Use numerical statistics only. Layout is validated separately."""
    pairs=analysis["lora"]
    tensors=analysis["tensors"]
    if len(pairs)!=4 or len(tensors)!=8:
        raise ValueError("Expected four complete attention pairs")
    layout=[]
    features=[]
    for proj in PROJECTIONS:
        name="base_model.model.model.layers.20.self_attn."+proj+"_proj"
        record=pairs[name+".weight"]
        a=tensors[name+".lora_A.weight"]
        b=tensors[name+".lora_B.weight"]
        rank,width=a["shape"]
        height,rank_b=b["shape"]
        if not (rank==rank_b==record["rank"]==16 and height>0 and width>0):
            raise ValueError("Unsupported rank")
        if a["nonfinite"] or b["nonfinite"] or a["dtype"]!="F32" or b["dtype"]!="F32":
            raise ValueError("Requires finite float32 weights")
        layout.append([width,height])
        features.extend([math.log(record["frobenius"]/math.sqrt(width*height)),
                         record["top_energy"],math.log(record["effective_rank"]),
                         record["peak_ratio"],record["spectral_entropy"],record["spectral_kurtosis"]])
    if not all(math.isfinite(v) for v in features):
        raise ValueError("Invalid features")
    return layout,features


def margin(profile,layout,values):
    if profile["layout"]!=layout or profile["features"]!=FEATURES:
        raise ValueError("Unsupported profile")
    if len(values)!=len(FEATURES):
        raise ValueError("Missing features")
    terms=[profile["intercept"]]
    for x,center,scale,coef in zip(values,profile["mean"],profile["scale"],profile["coef"],strict=True):
        if not scale>0:
            raise ValueError("Invalid scale")
        terms.append(coef*((x-center)/scale))
    result=math.fsum(terms)
    if not math.isfinite(result):
        raise ValueError("Invalid score")
    return result


def assess(report,family):
    details=report.metadata["lora_family"]={"family":family,"status":"unavailable"}
    try:
        weights=[f for f in report.files if f.kind=="safetensors"]
        if len(weights)!=1 or any(f.kind not in {"safetensors","text"} for f in report.files):
            raise ValueError("Snapshot layout")
        for record in report.files:
            declared=record.analysis.get("base_model_name_or_path")
            if declared is not None and declared!=BASES[family]:
                raise ValueError("Conflicting base")
        target=weights[0]
        if not target.sha256 or any(c.required and c.status!="pass" for c in target.checks):
            raise ValueError("Incomplete scan")
        layout,x=extract(target.analysis)
        raw=Path(__file__).with_name("family_profiles.json").read_bytes()
        profiles=json.loads(raw)
        profile=profiles[family]
        score=margin(profile,layout,x)
        calibration=json.loads(Path(__file__).with_name("family_thresholds.json").read_bytes())
        profile_hash=hashlib.sha256(raw).hexdigest()
        if profile_hash!=calibration["profile_sha256"]:
            raise ValueError("Stale calibration")
        cut=calibration["families"][family]["threshold"]
        if not math.isfinite(cut) or cut<0:
            raise ValueError("Invalid priority threshold")
    except (OSError,IndexError,ValueError,KeyError,TypeError,ArithmeticError):
        report.checks.append(Check("lora_family","unknown",
            "No compatible profile or incomplete evidence. Check base, rank, layers, dtype and projection shapes."))
        return
    priority="high" if score>cut else "normal" if score>=0 else "none"
    details.update(status="review" if score>=0 else "below_threshold",margin=score,
                   threshold=0,profiles_sha256=profile_hash,review_priority=priority,
                   priority_threshold=cut,
                   base=BASES[family],experimental=True)
    report.checks.append(Check("lora_family","pass",
        f"Experimental {family} margin {score:.4f}. Screening completed. This is not a safety probability."))
    if score>=0:
        report.findings.append(Finding("LORA_FAMILY_REVIEW","medium",target.path,
            "Experimental weight screen flagged this adapter. Verify provenance and behavior.",
            f"{family} margin {score:.4f}, review threshold 0, {priority} priority"))
