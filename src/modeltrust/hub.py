"""Pin a Hugging Face commit before downloading its inert files for local scanning."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path, PurePosixPath

from .report import Check, Finding, Report
from .scanner import Scanner


def scan_huggingface(repo_id: str, destination: str | Path, revision: str = "main",
                     max_download_bytes: int = 20 * 1024**3,
                     scanner: Scanner | None = None, *, preflight=False, reference=None) -> Report:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id) or ".." in repo_id:
        raise ValueError("Expected an owner/model Hugging Face repository ID")
    if max_download_bytes <= 0:
        raise ValueError("max_download_bytes must be positive")
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install the Hub extra: pip install 'modeltrust-scanner[hub]'") from exc
    api = HfApi()
    info = api.model_info(repo_id=repo_id, revision=revision, files_metadata=True, securityStatus=True)
    sha = info.sha
    report = Report(target=f"https://huggingface.co/{repo_id}", revision=sha)
    if scanner is not None:
        report.metadata["policy"] = scanner.options.policy
    if not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{40,64}", sha):
        report.checks.append(Check("hub_revision", "fail", "Could not pin an immutable commit"))
        return report
    siblings = info.siblings or []
    report.metadata.update(mode="preflight", owner=repo_id.split("/")[0], remote_inventory=[])
    security=getattr(info,"security_repo_status",None)
    if isinstance(security,dict) and security.get("containsInfected") is True:
        report.checks.append(Check("hub_security","fail","Hub reported an infected repository"))
        return report
    report.checks.append(Check("hub_security","unknown","No independent per-file malware verification from Hub",False))
    if not siblings or len(siblings)>(scanner or Scanner()).options.max_files:
        report.checks.append(Check("hub_inventory","invalid","Empty repository or file count exceeds budget"))
        return report
    known_total = 0
    seen=set()
    digests={}
    names = set()
    for item in siblings:
        name = item.rfilename
        parts = PurePosixPath(name).parts if isinstance(name, str) else ()
        if (not isinstance(name, str) or not name or not parts or name.startswith(("/", "\\")) or
                "\\" in name or ".." in parts or name != "/".join(parts) or name.casefold() in seen or
                parts[0].lower() in (".cache",".git") or ":" in name or
                any(ord(c)<32 for c in name) or any(x.rstrip(". ")!=x for x in parts)):
            report.checks.append(Check("hub_inventory", "fail", "Invalid or repeated remote filename"))
            report.findings.append(Finding("UNSAFE_REMOTE_FILENAME", "high", str(name), "Refusing repository download"))
            return report
        names.add(name)
        seen.add(name.casefold())
        lfs=getattr(item,"lfs",None)
        sha256=getattr(lfs,"sha256",None) if not isinstance(lfs,dict) else lfs.get("sha256")
        if sha256:
            digests[name]=sha256
        size = getattr(item, "size", None)
        if type(size) is not int or size < 0:
            report.checks.append(Check("hub_inventory", "unknown", f"Unknown size: {name}"))
            return report
        known_total += size
        report.metadata["remote_inventory"].append(dict(path=name,bytes=size,lfs_sha256=sha256))
        if name.lower().endswith((".py",".so",".dll",".bin",".pt",".pkl",".sh",".ckpt")):
            report.findings.append(Finding("REMOTE_REVIEW","medium",name,"Review before loading this repository"))
    report.metadata["remote_files"] = len(names)
    report.metadata["remote_bytes"] = known_total
    report.metadata["requested_revision"] = revision
    if known_total > max_download_bytes:
        report.checks.append(Check("download_budget", "unknown",
                                   f"Repository is {known_total} bytes; limit is {max_download_bytes} bytes"))
        return report
    report.checks.append(Check("hub_inventory", "pass", f"{len(names)} files, {known_total} declared bytes"))
    if preflight:
        report.checks.append(Check("file_contents","unknown","Preflight only. No weights downloaded"))
        return report
    target = Path(destination).absolute()
    if target.is_symlink():
        raise ValueError("Destination link rejected")
    if target.exists() and any(target.iterdir()):
        raise ValueError("Download destination must be a new or empty directory")
    target.mkdir(parents=True, exist_ok=True)
    # A commit SHA prevents a mutable branch from changing between inventory and download.
    # Materialize separately so hub client metadata is not part of the model.
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        snapshot_download(repo_id=repo_id, revision=sha, local_dir=staging)
        for name in sorted(names):
            src=Path(staging,name)
            if src.is_symlink() or not src.resolve().is_relative_to(Path(staging).resolve()) or not src.is_file():
                report.checks.append(Check("download_completeness","fail","Missing or unsafe download path"))
                return report
            dst=target/name
            dst.parent.mkdir(exist_ok=True,parents=True)
            if dst.is_symlink() or not dst.resolve().is_relative_to(target.resolve()) or dst.exists():
                raise ValueError("Unsafe destination")
            src.replace(dst)
    result = (scanner or Scanner()).scan(target, revision=sha,reference=reference)
    report.metadata.pop("mode")
    result.findings.extend(report.findings)
    result.target = report.target
    result.metadata.update(report.metadata)
    result.checks.extend(report.checks)
    observed = {f.path for f in result.files}
    missing = names - observed
    if missing:
        result.checks.append(Check("download_completeness", "unknown", f"{len(missing)} files missing from local scan"))
    else:
        result.checks.append(Check("download_completeness", "pass", "All declared paths inventoried"))
    sizes = {item.rfilename: item.size for item in siblings}
    for record in result.files:
        if record.path in sizes and record.size != sizes[record.path]:
            result.findings.append(Finding("DOWNLOAD_SIZE_MISMATCH", "high", record.path,
                                           "Downloaded file size differs from remote inventory"))
    for record in result.files:
        if record.path in digests and record.sha256!=digests[record.path]:
            result.findings.append(Finding("LFS_MISMATCH","high",record.path,"Hub content digest mismatch"))
    result.metadata["lfs_digests_available"]=len(digests)
    result.metadata["download_dir"] = str(target)
    return result
