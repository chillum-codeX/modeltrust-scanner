"""CLI with explicit non-zero exit codes for unassessed inputs."""
import argparse
import json
import sys
from pathlib import Path
from . import integrity,render
from .report import VERSION,EXITS
from .scanner import Scanner,ScanOptions
from .hub import scan_huggingface
from .family import BASES
from .policy import POLICIES


def parser():
    p=argparse.ArgumentParser(prog="modeltrust")
    p.add_argument("--version",action="version",version=VERSION)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("scan","hf","preflight"):
        c=sub.add_parser(name)
        c.add_argument("source",help="Directory or file" if name=="scan" else "Hub owner/model")
        c.add_argument("--revision",default=None)
        if name!="scan":
            c.add_argument("--max-download-gb",type=float,default=20.)
            if name=="hf":
                c.add_argument("--download-dir",required=True)
        c.add_argument("--out",help="Directory for JSON, HTML, Markdown, SARIF and inventory")
        for fmt in ("html","markdown","json","pdf","sarif"):
            c.add_argument("--"+fmt,metavar="PATH")
        if name=="preflight":
            continue
        c.add_argument("--mode",choices=["fast","standard","deep"],default="standard")
        c.add_argument("--policy", choices=POLICIES, default="default",
                       help="safetensors-only requires a signed inventory, ClamAV and no repository code")
        c.add_argument("--strict",action="store_true",help="Require numeric, signed manifest, antivirus and probe evidence")
        c.add_argument("--jobs",type=int,default=2)
        c.add_argument("--cache")
        c.add_argument("--lora-family",choices=sorted(BASES),
                       help="Experimental deep-mode screening for matching rank-16 layer-20 adapters")
        c.add_argument("--no-antivirus",action="store_true")
        c.add_argument("--no-modelscan",action="store_true")
        c.add_argument("--picklescan",action="store_true")
        c.add_argument("--yara-rules")
        c.add_argument("--semgrep-rules")
        for flag in ("modelaudit","fickling","osv"):
            c.add_argument("--"+flag,action="store_true")
        c.add_argument("--reference")
        c.add_argument("--expected-manifest")
        c.add_argument("--signature")
        c.add_argument("--public-key")
        c.add_argument("--sign-key",help="Sign exported report and inventory using a private PEM key")
        c.add_argument("--worker-image")
        c.add_argument("--probes")
    v=sub.add_parser("verify")
    v.add_argument("document")
    v.add_argument("signature")
    v.add_argument("public_key")
    serve=sub.add_parser("serve")
    serve.add_argument("root")
    serve.add_argument("--port",type=int,default=8765)
    serve.add_argument("--interval",type=int,default=300)
    serve.add_argument("--mode",choices=("fast","standard","deep"),default="standard")
    return p


def emit(r,a):
    files={}
    if a.out:
        d=Path(a.out)
        files=dict(json=d/"report.json",html=d/"report.html",markdown=d/"report.md",sarif=d/"report.sarif",inventory=d/"inventory.json")
    for key in ("json","html","markdown","sarif","pdf"):
        if getattr(a,key):
            files[key]=Path(getattr(a,key))
    ids=[p.resolve() for p in files.values()]
    if len(ids)!=len(set(ids)):
        raise ValueError("Use a separate output file for each format")
    if a.command!="preflight":
        root=Path(a.source if a.command=="scan" else a.download_dir).resolve()
        if any(p.is_relative_to(root) for p in ids):
            raise ValueError("Place reports outside the scanned input")
    protected=[Path(getattr(a,k)).resolve() for k in ("expected_manifest","signature","public_key","probes","sign_key","yara_rules","semgrep_rules","reference") if getattr(a,k,None)]
    outputs=ids.copy()
    if getattr(a,"sign_key",None):
        outputs.extend(Path(str(files[k])+".sig").resolve() for k in ("inventory","json"))
    if len(set(outputs))!=len(outputs) or any(p.is_relative_to(q) for p in outputs for q in protected):
        raise ValueError("Keep report files separate from trusted inputs")
    for fmt,p in files.items():
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.is_symlink():
            raise ValueError("Output link rejected")
        if fmt=="pdf":
            render.pdf(r,p)
            continue
        if fmt=="markdown":
            data=r.markdown().encode()
        elif fmt=="html":
            data=render.dashboard(r).encode()
        else:
            obj={"json":r.to_dict,"sarif":lambda:render.sarif(r),"inventory":lambda:integrity.manifest(r)}[fmt]()
            data=(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()
        p.write_bytes(data)
        if getattr(a,"sign_key",None) and fmt in ("json","inventory"):
            dest=Path(str(p)+".sig")
            if dest.is_symlink():
                raise ValueError("Output link rejected")
            dest.write_bytes(integrity.sign(data,a.sign_key))
    if r.metadata.get("mode")=="preflight":
        print("Declared remote inventory",r.metadata.get("remote_files","unknown"),"files,",r.metadata.get("remote_bytes","unknown"),"bytes")
    print(f"{r.decision}: {len(r.files)} files, {len(r.findings)} findings, scope {r.metadata.get('mode','limited')}")
    if not files:
        print(r.markdown())
    return EXITS[r.decision]


def execute(a):
    if a.command=="verify":
        integrity.verify(Path(a.document).read_bytes(),a.signature,a.public_key)
        print("Signature verified for the exact supplied bytes")
        return 0
    if a.command=="serve":
        from .service import serve
        serve(a.root,a.port,a.interval,a.mode)
        return 0
    if a.command=="preflight":
        return emit(scan_huggingface(a.source,None,a.revision or "main",int(a.max_download_gb*1024**3),preflight=True),a)
    if bool(a.worker_image)!=bool(a.probes):
        raise ValueError("Provide both a worker image and a probe file")
    if (a.signature or a.public_key) and not (a.signature and a.public_key and a.expected_manifest):
        raise ValueError("Provide a public key, detached signature and expected manifest together")
    if a.sign_key and not a.out:
        raise ValueError("Report signing requires --out")
    if a.mode=="fast" and (a.yara_rules or a.picklescan or a.worker_image or a.modelaudit or a.fickling or a.osv or a.semgrep_rules):
        raise ValueError("Select standard or deep mode for external engines")
    opts=ScanOptions(mode=a.mode,policy=a.policy,strict=a.strict,antivirus=not a.no_antivirus,lora_family=a.lora_family,
        modelscan=not a.no_modelscan,jobs=a.jobs,cache=a.cache,
        picklescan=a.picklescan,yara_rules=a.yara_rules,modelaudit=a.modelaudit,
        fickling=a.fickling,osv=a.osv,semgrep_rules=a.semgrep_rules)
    root=Path(a.source if a.command=="scan" else a.download_dir).resolve()
    for trusted in (a.expected_manifest,a.public_key,a.signature,a.probes,a.sign_key,a.yara_rules,a.semgrep_rules):
        if trusted and (not Path(trusted).is_file() or Path(trusted).resolve().is_relative_to(root)):
            raise ValueError("Supply existing trusted files outside the scanned directory")
    scanner=Scanner(opts)
    if a.command=="scan":
        root=a.source
        report=scanner.scan(root,a.revision,reference=a.reference)
    else:
        root=a.download_dir
        report=scan_huggingface(a.source,root,a.revision or "main",
                                 int(a.max_download_gb*1024**3),scanner,reference=a.reference)
    if a.expected_manifest:
        integrity.verify_manifest(report,a.expected_manifest,a.signature,a.public_key)
    if a.worker_image:
        from .behavior import evaluate
        evaluate(report,root,a.worker_image,a.probes)
    return emit(report,a)


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError,RuntimeError,ImportError,OSError,OverflowError) as exc:
        print("Command failed — "+render.safe(exc)[:300],file=sys.stderr)
        return 2
    except Exception as exc:
        print("Command failed — "+type(exc).__name__,file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
