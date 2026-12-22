"""Optional local scanners. No shell, no repository imports, no automatic installs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from .report import Finding,Check

CLAMAV_LIMIT = 1024**3
CLAMAV_FLAGS = ("--no-summary", "--alert-exceeds-max=yes", "--max-filesize=1024M", "--max-scansize=1536M")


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
        data = out.read(8193)
        result = data[:8192].decode("utf8", "replace").rstrip("\r\n")
        if len(data) > 8192:
            result += "\n[output truncated]"
        return proc.returncode, result.strip()


def clamav_batches(root, records):
    """Bound total bytes, command length and output size. Large files run alone."""
    directory = root.is_dir()
    batch = {}
    size = chars = 0
    for record in records:
        path = root / record.path if directory else root
        key = str(path.absolute())
        if path.is_symlink() or not path.is_file():
            record.checks.append(Check("clamav", "fail", "File no longer a regular file"))
            continue
        if not key.isprintable() or "\ufffd" in key:
            record.checks.append(Check("clamav", "unknown", "Path cannot be matched to engine output"))
            continue
        length = len(key.encode("utf8"))
        if batch and (len(batch) >= 32 or size + record.size > 64 * 1024**2 or chars + length > 4096):
            yield batch
            batch = {}
            size = chars = 0
        batch[key] = record
        size += record.size
        chars += length
    if batch:
        yield batch


def clamav_results(report, batch, rc, output):
    """Credit OK only when output accounts for each requested file exactly once."""
    seen, alerts, limited = set(), {}, set()
    ambiguous = rc not in (0, 1)
    stale = False
    for line in output.splitlines():
        path, _, status = line.rpartition(": ")
        if path not in batch:
            ambiguous = True
            if line.startswith("LibClamAV Warning:") and "virus database is older than" in line:
                stale = True
            continue
        if path in seen:
            ambiguous = True
        seen.add(path)
        if status.startswith("Heuristics.Limits.Exceeded"):
            limited.add(path)
        elif status.endswith(" FOUND"):
            alerts[path] = status[:120]
        elif status != "OK":
            ambiguous = True
    if seen != batch.keys() or rc != int(bool(alerts or limited)):
        ambiguous = True
    if rc == 1 and not alerts and not limited:
        # The engine signaled a detection, but no file can be attributed safely.
        report.checks.append(Check("clamav_attribution", "fail", "Unattributed ClamAV alert"))
    for path, record in batch.items():
        if path in alerts:
            detail = "Engine alert. Verify with local security team"
            report.findings.append(Finding("CLAMAV_ALERT", "high", record.path, detail, alerts[path]))
            record.checks.append(Check("clamav", "fail", detail))
        elif stale:
            record.checks.append(Check("clamav", "unknown", "ClamAV reported an outdated database. Update signatures and rescan."))
        elif ambiguous or path in limited:
            record.checks.append(Check("clamav", "unknown", "Engine limit or inconclusive batch output"))
        else:
            record.checks.append(Check("clamav", "pass", "ClamAV reported OK for this path"))


def scan_clamav(report, root, records, tool, timeout):
    report.metadata["clamav_batches"] = 0
    for batch in clamav_batches(root, records):
        report.metadata["clamav_batches"] += 1
        try:
            rc, output = run([tool, *CLAMAV_FLAGS, *batch], timeout)
        except (OSError, subprocess.TimeoutExpired):
            for record in batch.values():
                record.checks.append(Check("clamav", "unknown", "Execution error or timeout"))
            continue
        clamav_results(report, batch, rc, output)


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
        if name == "clamav":
            report.metadata["clamav_limit_bytes"] = CLAMAV_LIMIT
            for r in records:
                if r.size >= CLAMAV_LIMIT:
                    r.checks.append(Check(name, "unknown", "File meets or exceeds configured ClamAV limit (1 GiB)"))
            records = [r for r in records if r.size < CLAMAV_LIMIT]
            if not records:
                continue
        tool=shutil.which("clamscan" if name=="clamav" else name)
        if not tool or not os.path.isabs(tool):
            report.checks.append(Check(name,"unknown","Trusted executable missing from PATH",required))
            if name == "clamav":
                for r in records:
                    r.checks.append(Check(name, "unknown", "ClamAV unavailable"))
            continue
        try:
            rc,version=run([tool,"--version"],10)
            report.metadata.setdefault("engines",{})[name]=version[:160] if rc==0 else "unknown"
        except (OSError,subprocess.TimeoutExpired):
            report.metadata.setdefault("engines",{})[name]="unknown"
        if name == "clamav":
            scan_clamav(report, root, records, tool, options.tool_timeout)
            continue
        for r in records:
            p=root/r.path if root.is_dir() else root
            if p.is_symlink() or not p.is_file():
                r.checks.append(Check(name,"fail","File no longer a regular file"))
                continue
            args={"semgrep":["scan","--error","--metrics=off","--disable-version-check","--config",str(Path(options.semgrep_rules or ".").absolute())],
                  "osv-scanner":["scan","source","--offline","--lockfile"],
                  "fickling":["--check-safety"],"modelaudit":["scan","--format","json"],
                  "picklescan":["--path"],"modelscan":["-p"],
                  "yara":[str(Path(options.yara_rules or ".").absolute())]}[name]
            try:
                rc,out=run([tool,*args,str(p)],options.tool_timeout)
                detection=bool(out) and rc==0 if name=="yara" else rc==1
                status="pass" if rc==0 else "unknown"
                detail=f"Exit {rc}. No alert reported" if rc==0 else f"Exit {rc}. Check engine and database"
                if name=="yara" and rc==0 and "warning:" in out.lower():
                    detection=False
                    status,detail="unknown","YARA warning. Inspect rules"
                if detection:
                    status,detail="fail","Engine alert. Verify with local security team"
                    evidence=out.split()[0][:100] if name=="yara" else ""
                    report.findings.append(Finding(name.upper()+"_ALERT","high",r.path,detail,evidence))
                r.checks.append(Check(name,status,detail))
            except (OSError,subprocess.TimeoutExpired):
                r.checks.append(Check(name,"unknown","Execution error or timeout"))
