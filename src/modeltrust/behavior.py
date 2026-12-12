"""Run operator-supplied tests using an already installed, trusted worker image."""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import uuid
from .report import Check, Finding


def probes(path):
    if Path(path).stat().st_size>512000:
        raise ValueError("Probe file too large")
    items=json.loads(Path(path).read_text())
    if not isinstance(items,list) or not 1<=len(items)<=100:
        raise ValueError("Expected 1–100 probes")
    for x in items:
        if not isinstance(x,dict) or not isinstance(x.get("prompt"),str) or not 0<len(x["prompt"])<=4096:
            raise ValueError("Invalid prompt")
        if not any(k in x for k in ("must_include","must_exclude")):
            raise ValueError("Missing probe expectation")
        for key in ("must_include","must_exclude"):
            if key in x and (not isinstance(x[key],str) or not x[key].strip()):
                raise ValueError("Invalid expectation")
    return items


def score(report,items,outputs):
    if not items or not isinstance(outputs,list) or len(outputs)!=len(items) or not all(
            isinstance(x,str) and x.strip() for x in outputs):
        raise ValueError("Incomplete behavior response")
    failed=[]
    for i,(test,out) in enumerate(zip(items,outputs)):
        if ("must_include" in test and test["must_include"].casefold() not in out.casefold()) or (
                "must_exclude" in test and test["must_exclude"].casefold() in out.casefold()):
            failed.append(i+1)
    report.checks[:]=[x for x in report.checks if x.name!="behavioral_backdoor"]
    report.metadata["behavior"]={"count":len(items),"failed":failed}
    report.checks.append(Check("behavior_probes","fail" if failed else "pass",
        f"{len(items)} predefined prompts, {len(failed)} expectation failures. No general trigger guarantee."))
    if failed:
        report.findings.append(Finding("PROBE_FAILURE","high","behavior","Review failed policy probes",str(failed)))


def evaluate(report,root,image,probe_file,timeout=600):
    import hashlib
    import shutil
    docker=shutil.which("docker")
    root=Path(root).resolve()
    if not re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}",image) or image.startswith("-"):
        raise ValueError("Use a trusted preloaded image pinned by digest")
    if not docker or not root.is_dir() or "," in str(root):
        report.checks.append(Check("behavior_runner","unknown","Requires Docker and an eligible local directory"))
        return
    if (report.decision in ("invalid","block") or report.findings or any(
        x.required and x.status!="pass" and x.name!="behavioral_backdoor" for x in report.all_checks())
        or not any(f.kind=="safetensors" for f in report.files)
        or any(f.kind not in ("safetensors","text") for f in report.files)):
        report.checks.append(Check("behavior_runner","unknown","Requires a complete, finding-free Safetensors and text snapshot"))
        return
    items=probes(probe_file)
    report.metadata.update(worker=image,probes_sha256=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest())
    name="modeltrust-"+uuid.uuid4().hex
    argv=[docker,"run","--pull=never","--name",name,"--rm","-i","--network=none","--read-only",
          "--cap-drop=ALL","--security-opt=no-new-privileges","--user=65534:65534","--pids-limit=128",
          "--memory=8g","--cpus=2","--tmpfs=/tmp:rw,noexec,nosuid,size=128m",
          "--mount",f"type=bind,src={root},dst=/model,readonly",image]
    try:
        with tempfile.TemporaryFile() as out:
            result=subprocess.run(argv,input=json.dumps([i["prompt"] for i in items]).encode(),
                stdout=out,stderr=subprocess.DEVNULL,timeout=timeout)
            if result.returncode or out.tell()>2**20:
                raise ValueError("Worker unavailable")
            out.seek(0)
            score(report,items,json.load(out))
    except (ValueError,OSError,subprocess.TimeoutExpired):
        report.checks.append(Check("behavior_runner","unknown","Worker failed, timed out or produced incomplete output"))
        try:
            subprocess.run([docker,"rm","-f",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
        except (OSError,subprocess.TimeoutExpired):
            pass
