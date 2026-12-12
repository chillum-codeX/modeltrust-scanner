"""Optional local scanners. No shell, no repository imports, no automatic installs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from .report import Finding,Check


def run(argv,timeout):
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as out:
        env={k:v for k,v in os.environ.items() if k in ("PATH","LANG","SYSTEMROOT","WINDIR","VIRTUAL_ENV")}
        if "OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY" in os.environ:
            env["OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY"]=os.environ["OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY"]
        # Redirected Python consoles on Windows may use a legacy code page.
        # Keep temporary engine files in the per-run workspace.
        env.update(MODELAUDIT_NO_TELEMETRY="1",DO_NOT_TRACK="1",HOME=cwd,
                   TEMP=cwd,TMP=cwd,TMPDIR=cwd,PYTHONIOENCODING="utf-8",
                   PYTHONNOUSERSITE="1",PYTHONSAFEPATH="1")
        proc=subprocess.run(argv,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                        stdout=out,stderr=subprocess.STDOUT,timeout=timeout,check=False)
        out.seek(0)
        return proc.returncode,out.read(8192).decode("utf8","replace").strip()


def external(report,root,options):
    enabled={"clamav":options.antivirus,"modelscan":options.modelscan,
             "picklescan":options.picklescan,"yara":bool(options.yara_rules),
             "semgrep":bool(options.semgrep_rules),"fickling":options.fickling,
             "osv-scanner":options.osv,"modelaudit":options.modelaudit}
    for name,active in enabled.items():
        records=[r for r in report.files if r.sha256 and
                 (name in ("clamav","yara","modelaudit") or
                  (name=="osv-scanner" and Path(r.path).name.lower() in ("requirements.txt","poetry.lock","package-lock.json","uv.lock","pipfile.lock")) or
                  (name=="semgrep" and r.kind=="code") or
                  (name=="fickling" and r.kind=="pickle") or
                  (name in ("picklescan","modelscan") and r.kind in ("pickle","zip")) or
                  (name=="modelscan" and r.path.lower().endswith((".h5",".keras",".pb"))))]
        required=name=="clamav" or (active and bool(records))
        if not active or not records:
            report.checks.append(Check(name,"skipped","Disabled" if not active else "No applicable files",
                                       options.strict and name=="clamav"))
            continue
        tool=shutil.which("clamscan" if name=="clamav" else name)
        if not tool or not os.path.isabs(tool):
            report.checks.append(Check(name,"unknown","Trusted executable missing from PATH",required))
            continue
        try:
            rc,version=run([tool,"--version"],10)
            report.metadata.setdefault("engines",{})[name]=version[:160] if rc==0 else "unknown"
        except (OSError,subprocess.TimeoutExpired):
            report.metadata.setdefault("engines",{})[name]="unknown"
        for r in records:
            p=root/r.path if root.is_dir() else root
            if p.is_symlink() or not p.is_file():
                r.checks.append(Check(name,"fail","File no longer a regular file"))
                continue
            args={"semgrep":["scan","--error","--metrics=off","--disable-version-check","--config",str(Path(options.semgrep_rules or ".").absolute())],
                  "osv-scanner":["scan","source","--offline","--lockfile"],
                  "fickling":["--check-safety"],"modelaudit":["scan","--format","json"],
                  "picklescan":["--path"],"modelscan":["-p"],
                  "clamav":["--no-summary","--alert-exceeds-max=yes","--max-filesize=1024M","--max-scansize=1536M"],
                  "yara":[str(Path(options.yara_rules or ".").absolute())]}[name]
            if name=="clamav" and r.size>=1024**3:
                r.checks.append(Check(name,"unknown","File meets or exceeds configured ClamAV limit (1 GiB)"))
                continue
            try:
                rc,out=run([tool,*args,str(p)],options.tool_timeout)
                detection=bool(out) and rc==0 if name=="yara" else rc==1
                status="pass" if rc==0 else "unknown"
                detail=f"Exit {rc}. No alert reported" if rc==0 else f"Exit {rc}. Check engine and database"
                if name=="yara" and rc==0 and "warning:" in out.lower():
                    detection=False
                    status,detail="unknown","YARA warning. Inspect rules"
                if name=="clamav" and ("Heuristics.Limits.Exceeded" in out or (rc==0 and not out.endswith(": OK"))):
                    detection=False
                    status,detail="unknown","Engine limit or inconclusive output"
                if detection:
                    status,detail="fail","Engine alert. Verify with local security team"
                    evidence=out.split()[0][:100] if name=="yara" else ""
                    if name=="clamav":
                        evidence=out.rsplit(": ",1)[-1][:120]
                    report.findings.append(Finding(name.upper()+"_ALERT","high",r.path,detail,evidence))
                r.checks.append(Check(name,status,detail))
            except (OSError,subprocess.TimeoutExpired):
                r.checks.append(Check(name,"unknown","Execution error or timeout"))
