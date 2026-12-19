"""Bounded, static parsing. This module never deserializes an object or runs model code."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from . import archives, pickles
from .report import Check, Finding


DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "F8_E4M3FN": 1, "F8_E5M2FNUZ": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
               "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
               "C64": 8, "C128": 16}
PICKLE_EXT = {".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle", ".npy"}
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
    if prefix.startswith(b"\x89HDF\r\n\x1a\n") or lower.endswith((".h5", ".hdf5")):
        return "hdf5"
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
    if lower.endswith((".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".license",".jinja",".jinja2",".gitattributes",".csv",".tiktoken")) or lower in {"license", "readme"}:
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
    return pickles.inspect_pickle(f, name, limit, size)


def inspect_numpy(f, name: str, size: int, limit: int):
    # Object arrays contain pickles. Other dtypes are checked against the payload size.
    head = f.read(min(size, 1_100_000))
    return archives.inspect_npy(head, size, name, lambda off: (f.seek(off), f)[1], limit)


def inspect_zip(f, name: str, member_limit: int, max_members: int, pickle_budget: int = 256 * 1024**2):
    return archives.inspect_zip(f, name, member_limit, max_members, pickle_budget)


def inspect_code(f, name: str, limit: int, size: int):
    findings = [Finding("REVIEW_REPOSITORY_CODE", "medium", name, "Executable repository file requires source review")]
    if size > limit:
        return [Check("code_patterns", "unknown", "Source exceeds inspection limit")], findings
    source = f.read(limit).decode("utf-8", errors="replace")
    matches = sorted(set(CODE_PATTERN.findall(source)))
    if matches:
        findings.append(Finding("SUSPICIOUS_CODE_PATTERN", "medium", name,
                                "Review code paths that can execute or fetch external content", ", ".join(matches[:10])))
    return [Check("code_patterns", "pass", "Heuristic scan only; manual code review required")], findings
