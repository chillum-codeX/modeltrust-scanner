"""Detached Ed25519 signatures. Keys are supplied outside the scanned repository."""
import json
import hashlib
import re
from pathlib import Path
from .report import Finding, Check


def unique(items):
    d={}
    for k,v in items:
        if k in d:
            raise ValueError("Duplicate JSON key")
        d[k]=v
    return d


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def manifest(report):
    return dict(revision=report.revision,files={r.path:r.sha256 for r in report.files})


def digest(report):
    return hashlib.sha256(canonical(manifest(report)["files"])).hexdigest()


def sign(data,key):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    private=load_pem_private_key(Path(key).read_bytes(),password=None)
    if not isinstance(private,Ed25519PrivateKey):
        raise ValueError("Expected Ed25519 signing key")
    return private.sign(data)


def verify(data,signature,key):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    public=load_pem_public_key(Path(key).read_bytes())
    if not isinstance(public,Ed25519PublicKey):
        raise ValueError("Expected Ed25519 public key")
    public.verify(Path(signature).read_bytes(),data)


def verify_manifest(report,manifest_path,signature=None,key=None):
    try:
        p=Path(manifest_path)
        if p.stat().st_size>32*1024**2:
            raise ValueError("Manifest exceeds limit")
        data=p.read_bytes()
        if key or signature:
            if not key or not signature:
                raise ValueError("Provide both signature and public key")
            try:
                verify(data,signature,key)
            except ImportError:
                report.checks.append(Check("signature","unknown","Install sign extra"))
                return
            except Exception:
                report.checks.append(Check("signature","fail","Signature verification failed"))
                return
            report.checks.append(Check("signature","pass","Manifest verified against supplied Ed25519 key"))
        obj=json.loads(data,object_pairs_hook=unique)
        expected=obj["files"]
        if not isinstance(expected,dict) or not expected or not all(
                isinstance(v,str) and re.fullmatch("[a-fA-F0-9]{64}",v) for v in expected.values()):
            raise ValueError("Invalid file digest map")
        actual=manifest(report)["files"]
        missing=set(expected)-set(actual)
        extra=set(actual)-set(expected)
        failed=False
        if obj.get("revision") is not None and obj["revision"]!=report.revision:
            report.findings.append(Finding("REVISION_MISMATCH","high","manifest","Revision differs or is unavailable"))
            failed=True
        for name in expected.keys()&actual.keys():
            if actual[name] != expected[name].lower():
                report.findings.append(Finding("HASH_MISMATCH","critical",name,"Trusted file digest differs or cannot be verified"))
                failed=True
        if missing or extra:
            report.findings.append(Finding("MANIFEST_INVENTORY","high","manifest",
                f"{len(missing)} missing, {len(extra)} extra files",str(sorted(missing|extra)[:10])[:500]))
            failed=True
        if not failed and key and signature:
            report.checks[:]=[c for c in report.checks if c.name!="publisher"]
            report.checks.append(Check("publisher","pass","Exact inventory bound to supplied public key"))
        report.checks.append(Check("trusted_manifest","fail" if failed else "pass",
                                   "Expected exact file set and SHA-256 values"))
    except (OSError,ValueError,TypeError,KeyError,RecursionError):
        report.checks.append(Check("trusted_manifest","unknown","Missing or malformed manifest or signature parameters"))
