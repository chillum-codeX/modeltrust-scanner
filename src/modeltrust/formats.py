"""Bounded, static parsing. This module never deserializes an object or runs model code."""

from __future__ import annotations

import io
import json
import pickletools
import re
import zipfile
from pathlib import PurePosixPath

from .report import Check, Finding
from .source import MAX_SOURCE, review_python


DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "F8_E4M3FN": 1, "F8_E5M2FNUZ": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
               "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
               "C64": 8, "C128": 16}
PICKLE_EXT = {".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle", ".npy"}
DEPENDENCY_FILES = frozenset({
    "pipfile", "pipfile.lock", "poetry.lock", "uv.lock", "pdm.lock",
    "pyproject.toml", "setup.cfg", "environment.yml", "environment.yaml",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
})


def dependency_file(name):
    base = PurePosixPath(name).name.lower()
    return base in DEPENDENCY_FILES or (
        base.startswith(("requirements", "constraints")) and base.endswith((".txt", ".in", ".lock"))
    )

RISKY_GLOBAL = re.compile(
    r"(?:^|\s)(?:builtins|__builtin__)\s+(?:eval|exec|compile|open|__import__)\b"
    r"|(?:^|\s)(?:os|posix|nt|subprocess|runpy|importlib|marshal|ctypes|socket|shutil|site)\s+",
    re.I,
)
CODE_PATTERN = re.compile(
    r"\b(?:exec\s*\(|eval\s*\(|subprocess\.|os\.system\s*\(|pickle\.loads?\s*\(|"
    r"torch\.load\s*\(|trust_remote_code\s*=\s*True|requests\.(?:get|post)\s*\()"
)


def kind_for(name: str, prefix: bytes) -> str:
    lower = name.lower()
    if prefix.startswith((b"\x7fELF",b"\xcf\xfa\xed\xfe")) or (prefix.startswith(b"MZ") and prefix[8:9]!=b"{") or lower.endswith((".whl",".so",".pyd",".dll",".exe",".dylib")):
        return "executable"
    if prefix.startswith(b"GGUF") or lower.endswith(".gguf"):
        return "gguf"
    if lower.endswith(".onnx"):
        return "onnx"
    if lower.endswith((".pt",".pth",".bin",".ckpt",".pytorch",".pkl",".pickle",".joblib",".dill")) and not prefix.startswith(b"PK"):
        return "pickle"
    if lower.endswith(".safetensors") or (prefix[8:9]==b"{" and 2<=int.from_bytes(prefix[:8],"little")<=100_000_000):
        return "safetensors"
    if prefix.startswith(b"PK\x03\x04") or prefix.startswith(b"PK\x05\x06"):
        return "zip"
    if lower.endswith(".npy") or prefix.startswith(b"\x93NUMPY"):
        return "numpy"
    if lower.endswith(tuple(PICKLE_EXT)) or (prefix and prefix[0] == 0x80 and len(prefix) > 1 and prefix[1] <= 5):
        return "pickle"
    if prefix.startswith(b"#!") or lower.endswith((".py",".pyc",".pth",".bash",".cmd",".rb",".pl", ".sh", ".ipynb", ".js", ".bat", ".ps1")):
        return "code"
    if dependency_file(lower) or lower.endswith((".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".license",".jinja",".jinja2",".gitattributes",".csv",".tiktoken")) or lower in {"license", "readme"}:
        return "text"
    return "unknown"


def parse_safetensors(f, size: int, name: str, max_header: int):
    findings: list[Finding] = []
    if size < 10:
        return [Check("safetensors_structure", "fail", "File too short")], [Finding("INVALID_SAFETENSORS", "high", name, "Truncated header")]
    length = int.from_bytes(f.read(8), "little")
    if length < 2 or length > max_header or length > size - 8:
        detail = f"Header size {length} invalid or exceeds scan limit {max_header}"
        status = "unknown" if length > max_header and length <= size - 8 else "fail"
        return [Check("safetensors_structure", status, detail)], ([] if status == "unknown" else [Finding("INVALID_SAFETENSORS", "high", name, detail)])

    def no_duplicates(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate key {k[:80]}")
            d[k] = v
        return d

    try:
        raw = f.read(length)
        if not raw.startswith(b"{"):
            raise ValueError("header must begin with object")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates,
                            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if not isinstance(header, dict):
            raise ValueError("header is not a dictionary")
        payload = size - 8 - length
        intervals = []
        unknown_dtype = set()
        metadata = header.pop("__metadata__", {})
        if (not isinstance(metadata, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
        )):
            raise ValueError("invalid metadata")
        for tensor, value in header.items():
            if not isinstance(value, dict) or not isinstance(tensor, str):
                raise ValueError("invalid tensor descriptor")
            dtype, shape, offsets = (value.get(k) for k in ("dtype", "shape", "data_offsets"))
            if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"invalid descriptor for {tensor[:80]}")
            if any(type(n) is not int or n < 0 for n in shape) or any(type(n) is not int or n < 0 for n in offsets):
                raise ValueError(f"invalid shape/offset for {tensor[:80]}")
            start, end = offsets
            if start > end or end > payload:
                raise ValueError(f"out-of-bounds offsets for {tensor[:80]}")
            if len(shape)>64 or any(n>2**63-1 for n in shape):
                raise ValueError("shape exceeds bounds")
            count = 0 if 0 in shape else 1
            for n in shape:
                count *= n
                if count > payload + 1:  # prevent huge integers from hostile shape metadata
                    break
            if dtype in DTYPE_BYTES and (end - start != count * DTYPE_BYTES[dtype]):
                raise ValueError(f"shape/byte count mismatch for {tensor[:80]}")
            if dtype not in DTYPE_BYTES:
                unknown_dtype.add(dtype[:80])
            intervals.append((start, end))
        if not intervals or not payload:
            return [Check("safetensors_structure","invalid","No weights in container")], []
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError("tensor offsets overlap or leave gaps")
            cursor = end
        if cursor != payload:
            raise ValueError("unclaimed bytes after tensors")
        if unknown_dtype:
            return [Check("safetensors_structure", "unknown", f"Unknown dtype(s): {', '.join(sorted(unknown_dtype))}")], findings
        return [Check("safetensors_structure", "pass", f"{len(intervals)} tensors, offsets and sizes valid")], findings
    except (ValueError, UnicodeDecodeError, TypeError, RecursionError, OverflowError) as exc:
        detail = str(exc)[:160]
        return [Check("safetensors_structure", "fail", detail)], [Finding("INVALID_SAFETENSORS", "high", name, "Malformed tensor container", detail)]


def inspect_pickle(f, name: str, limit: int, size: int):
    findings = [Finding("UNSAFE_SERIALIZATION", "high", name,
                        "Pickle-derived format may run code when loaded; do not deserialize untrusted artifacts")]
    if size > limit:
        return [Check("pickle_opcodes", "unknown", f"Over {limit} byte inspection limit")], findings
    try:
        data = f.read(limit + 1)
        if len(data) > limit:
            return [Check("pickle_opcodes", "unknown", "Exceeds inspection limit")], findings
        globals_seen = []
        stack = []
        memo = {}
        unknown = object()
        reduce_count = 0
        for idx,(op, arg, _) in enumerate(pickletools.genops(data)):
            if idx > 250000 or len(globals_seen)>4000:
                return [Check("pickle_opcodes","unknown","Instruction budget exceeded")],findings
            if op.name in {"GLOBAL", "INST"}:
                globals_seen.append(str(arg))
                stack.append(unknown)
            elif op.name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING"}:
                stack.append(arg)
            elif op.name in {"BINPUT", "LONG_BINPUT", "PUT"} and stack:
                memo[int(arg)] = stack[-1]
            elif op.name == "MEMOIZE" and stack:
                memo[len(memo)] = stack[-1]
            elif op.name in {"BINGET", "LONG_BINGET", "GET"}:
                stack.append(memo.get(int(arg), unknown))
            elif op.name == "STACK_GLOBAL":
                func = stack.pop() if stack else unknown
                module = stack.pop() if stack else unknown
                if isinstance(func, str) and isinstance(module, str):
                    globals_seen.append(f"{module[:128]} {func[:128]}")
                else:
                    globals_seen.append("dynamic STACK_GLOBAL")
                stack.append(unknown)
            elif op.name in {"REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ"}:
                reduce_count += 1
                stack.clear()  # uncertain stack effect; do not resolve later globals speculatively
            elif op.name in {"POP", "POP_MARK"}:
                stack.clear()
        for item in globals_seen[:300]:
            if RISKY_GLOBAL.search(item):
                findings.append(Finding("DANGEROUS_PICKLE_GLOBAL", "critical", name,
                                        "Potentially executable pickle global", item[:160]))
        status = "unknown" if any(x == "dynamic STACK_GLOBAL" for x in globals_seen) else "pass"
        return [Check("pickle_opcodes", status, f"{len(globals_seen)} globals, {reduce_count} construction opcodes; static heuristic only")], findings
    except (ValueError, EOFError, UnicodeDecodeError, OverflowError, IndexError, MemoryError) as exc:
        return [Check("pickle_opcodes", "unknown", f"Cannot parse pickle: {type(exc).__name__}: {str(exc)[:100]}")], findings


def inspect_numpy(f, name: str, size: int, limit: int):
    # NPY object arrays contain pickles. Shape and dtype header parsed as text only.
    if size < 10 or f.read(6) != b"\x93NUMPY":
        return [Check("numpy_header", "unknown", "Invalid or unrecognized NPY header")], []
    version = f.read(2)
    length_bytes = f.read(2 if version[0] == 1 else 4)
    header_len = int.from_bytes(length_bytes, "little")
    if len(length_bytes) not in (2,4) or f.tell()+header_len>size or header_len > min(limit, 1_000_000) or header_len > size:
        return [Check("numpy_header", "unknown", "Header too large or truncated")], []
    header = f.read(header_len).decode("latin-1", errors="replace")
    if re.search(r"['\"]descr['\"]\s*:\s*['\"][^'\"]*O\d*['\"]", header):
        return [Check("numpy_header", "fail", "Object dtype may contain pickle")], [
            Finding("NUMPY_OBJECT_PICKLE", "high", name, "Object dtype NPY may deserialize pickle")]
    return [Check("numpy_header", "unknown", "Header heuristic only. Array payload not parsed")], []


def inspect_zip(f, name: str, member_limit: int, max_members: int):
    findings: list[Finding] = []
    checks: list[Check] = []
    try:
        f.seek(0,2)
        length=f.tell()
        f.seek(max(0,length-65557))
        tail=f.read(65557)
        pos=tail.rfind(b"PK\x05\x06")
        if pos<0 or len(tail)-pos<22 or int.from_bytes(tail[pos+12:pos+16],"little")>member_limit or int.from_bytes(tail[pos+10:pos+12],"little")>=min(max_members+1,65535):
            return [Check("zip_directory","unknown","Large, ZIP64 or missing directory")], findings
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            members = z.infolist()
            if len(members) > max_members:
                return [Check("zip_members", "unknown", f"More than {max_members} entries")], findings
            seen=set()
            remaining=member_limit
            scanned = 0
            skipped = 0
            for member in members:
                member_name = member.filename
                if member_name.casefold() in seen or ":" in member_name:
                    findings.append(Finding("AMBIGUOUS_ARCHIVE_PATH","high",name,"Repeated or ambiguous member name"))
                seen.add(member_name.casefold())
                parts = PurePosixPath(member_name).parts
                if member_name.startswith(("/", "\\")) or ".." in parts or "\\" in member_name:
                    findings.append(Finding("ARCHIVE_PATH_TRAVERSAL", "high", name, "Unsafe archive member path", member_name[:160]))
                if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    findings.append(Finding("ARCHIVE_SYMLINK", "high", name, "Archive contains a symbolic link", member_name[:160]))
                if member.flag_bits & 0x1:
                    checks.append(Check("zip_encryption", "unknown", f"Encrypted entry: {member_name[:120]}"))
                    continue
                if member.is_dir():
                    continue
                # ZIP entries are never extracted to disk. Only bounded pickle entries are read.
                kind = kind_for(member_name, b"")
                if kind == "pickle" or member_name.endswith("/data.pkl"):
                    findings.append(Finding("ARCHIVED_PICKLE","high",name,"Pickle-bearing archive", member_name[:120]))
                    if member.file_size > remaining or (member.compress_size and member.file_size > member.compress_size * 100):
                        skipped += 1
                        continue
                    remaining -= member.file_size
                    with z.open(member) as item:
                        blob = item.read(member_limit + 1)
                    if len(blob) > member_limit:
                        skipped += 1
                        continue
                    subchecks, subfindings = inspect_pickle(io.BytesIO(blob), f"{name}!{member_name}", member_limit, len(blob))
                    checks.extend(subchecks)
                    findings.extend(subfindings)
                    scanned += 1
                else:
                    if kind in {"code","executable"}:
                        findings.append(Finding("ARCHIVE_CODE","high",name,"Executable archive member",member_name[:120]))
                    skipped += 1
            checks.append(Check("zip_members", "unknown",
                                f"{len(members)} entries; {scanned} pickle entries inspected; {skipped} entries uninspected"))
    except (zipfile.BadZipFile, RuntimeError, OSError, ValueError, EOFError) as exc:
        checks.append(Check("zip_members", "unknown", f"Could not inspect archive: {str(exc)[:120]}"))
    return checks, findings


def inspect_code(f, name: str, limit: int, size: int):
    findings = [Finding("REVIEW_REPOSITORY_CODE", "medium", name, "Executable repository file requires source review")]
    if size > limit:
        return [Check("code_patterns", "unknown", "Source exceeds inspection limit")], findings
    if name.lower().endswith(".py"):
        if size > MAX_SOURCE:
            return [Check("code_patterns", "unknown", "Python source exceeds syntax inspection budget")], findings
        hits = review_python(f.read(size))
        if hits is None:
            return [Check("code_patterns", "unknown", "Python syntax unavailable or budget exceeded")], findings
        if hits:
            evidence = ", ".join(f"{category} at line {line}" for line, category in hits[:10])
            findings.append(Finding("SUSPICIOUS_CODE_PATTERN", "medium", name,
                                    "Review these Python calls before allowing repository code", evidence))
        return [Check("code_patterns", "pass", f"Static Python inspection found {len(hits)} review signals")], findings
    source = f.read(size).decode("utf-8", errors="replace")
    matches = sorted(set(CODE_PATTERN.findall(source)))
    if matches:
        findings.append(Finding("SUSPICIOUS_CODE_PATTERN", "medium", name,
                                "Review code paths that can execute or fetch external content", ", ".join(matches[:10])))
    return [Check("code_patterns", "pass", "Heuristic scan only; manual code review required")], findings
