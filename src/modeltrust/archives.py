"""ZIP, NumPy and Keras inspection. Members are read from local headers as loaders read them; nothing is extracted or loaded."""
from __future__ import annotations

import ast
import io
import json
import math
import re
import struct
import zipfile
import zlib
from pathlib import PurePosixPath

from . import pickles
from .report import Check, Finding

NPY_MAGIC = b"\x93NUMPY"
TORCH_INERT = re.compile(r"(?:^|/)(?:data/\d+|\.data/[\w.-]+|version|byteorder|\.format_version|\.storage_alignment"
                         r"|data/serialization_id)$")
CODE_SUFFIX = (".py", ".pyc", ".sh", ".bat", ".ps1", ".js", ".so", ".dll", ".dylib", ".exe", ".pyd")


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- NumPy
def _itemsize(descr):
    """Bytes per element for a NumPy dtype description, or None if object or unsized."""
    if isinstance(descr, str):
        m = re.fullmatch(r"([<>|=])?([a-zA-Z?])(\d*)(\[[^\]]+\])?", descr)
        if not m or m[2] == "O" or not m[3]:
            return None
        return int(m[3]) * (4 if m[2] == "U" else 1)
    if isinstance(descr, list):
        total = 0
        for item in descr:
            if not isinstance(item, tuple) or len(item) not in (2, 3):
                return None
            size = _itemsize(item[1])
            if size is None:
                return None
            if len(item) == 3:
                shape = item[2] if isinstance(item[2], tuple) else (item[2],)
                if not all(type(x) is int and x >= 0 for x in shape):
                    return None
                size *= math.prod(shape)
            total += size
        return total
    return None


def _has_object(descr):
    if isinstance(descr, str):
        return bool(re.fullmatch(r"[<>|=]?O\d*", descr))
    if isinstance(descr, (list, tuple)):
        return any(_has_object(x) for x in descr)
    return False


def npy_header(head: bytes):
    """Parse an NPY header. Returns (descr, shape, data_offset)."""
    if not head.startswith(NPY_MAGIC) or len(head) < 10:
        raise ValueError("Missing NPY magic")
    major = head[6]
    if major not in (1, 2, 3):
        raise ValueError("Unsupported NPY version")
    width = 2 if major == 1 else 4
    length = int.from_bytes(head[8:8 + width], "little")
    start = 8 + width
    if length > 1_000_000 or len(head) < start + length:
        raise ValueError("NPY header truncated or too large")
    text = head[start:start + length].decode("latin-1" if major < 3 else "utf-8")
    meta = ast.literal_eval(text)
    if not isinstance(meta, dict) or set(meta) != {"descr", "fortran_order", "shape"}:
        raise ValueError("Unexpected NPY header keys")
    shape = meta["shape"]
    if not isinstance(shape, tuple) or not all(type(x) is int and x >= 0 for x in shape) or \
            not isinstance(meta["fortran_order"], bool):
        raise ValueError("Invalid NPY shape or order")
    return meta["descr"], shape, start + length


def inspect_npy(head: bytes, size: int, name: str, payload=None, limit=16 * 1024**2):
    """Validate an NPY header against the payload size. payload(offset) returns a file positioned there."""
    try:
        descr, shape, offset = npy_header(head)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError, UnicodeDecodeError) as exc:
        return [Check("numpy_header", "fail", "Malformed NPY header")], [
            Finding("INVALID_STRUCTURE", "high", name, "Invalid NPY header", str(exc)[:120])]
    if _has_object(descr):
        findings = [Finding("NUMPY_OBJECT_PICKLE", "high", name, "Object dtype NPY deserializes a pickle when loaded")]
        checks = [Check("numpy_header", "fail", "Object dtype stores a pickle")]
        if payload is not None and size > offset:
            sub_checks, sub = pickles.inspect_pickle(payload(offset), name, limit, size - offset)
            checks += sub_checks
            findings += [f for f in sub if f.id != "UNSAFE_SERIALIZATION"]
        return checks, findings
    itemsize = _itemsize(descr)
    if itemsize is None:
        return [Check("numpy_header", "unknown", f"Unsized dtype {str(descr)[:60]}")], []
    expected = offset + math.prod(shape) * itemsize
    if size < expected:
        return [Check("numpy_header", "fail", "Array payload truncated")], [
            Finding("INVALID_STRUCTURE", "high", name, "NPY payload shorter than its header declares")]
    findings = []
    if size > expected:
        findings.append(Finding("TRAILING_DATA", "medium", name, "Bytes follow the declared NPY array",
                                f"{size - expected} bytes"))
    return [Check("numpy_header", "pass", f"{descr} {shape}, payload size matches header")], findings


# ---------------------------------------------------------------- ZIP
def _raw(f, info, cap):
    """Read a member through its local header, using central-directory sizes as miniz does.

    Encryption and other flag bits are ignored, as PyTorch's reader ignores them.
    Returns (local_name, data, truncated)."""
    f.seek(info.header_offset)
    head = f.read(30)
    if len(head) < 30 or head[:4] != b"PK\x03\x04":
        raise ValueError("Missing local file header")
    n, m = struct.unpack("<HH", head[26:30])
    local = f.read(n)
    f.seek(info.header_offset + 30 + n + m)
    left = info.compress_size
    if info.compress_type == zipfile.ZIP_STORED:
        data = f.read(min(left, cap + 1))
        if len(data) < min(left, cap + 1):
            raise ValueError("Member data truncated")
        return local, data[:cap], len(data) > cap
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise Unsupported(f"compression method {info.compress_type}")
    out = bytearray()
    d = zlib.decompressobj(-15)
    while left and len(out) <= cap:
        chunk = f.read(min(left, 1 << 20))
        if not chunk:
            raise ValueError("Member data truncated")
        left -= len(chunk)
        buf = chunk
        while buf and len(out) <= cap:
            out += d.decompress(buf, cap + 1 - len(out))
            buf = d.unconsumed_tail
    return local, bytes(out[:cap]), len(out) > cap


def _decode_name(raw, flags):
    return raw.decode("utf-8" if flags & 0x800 else "cp437", "replace")


def inspect_zip(f, name: str, limit: int, max_members: int, pickle_budget: int = 256 * 1024**2):
    findings: list[Finding] = []
    checks: list[Check] = []
    try:
        f.seek(0, 2)
        length = f.tell()
        f.seek(max(0, length - 65557))
        tail = f.read(65557)
        pos = tail.rfind(b"PK\x05\x06")
        if pos < 0 or len(tail) - pos < 22:
            return [Check("zip_directory", "unknown", "Missing central directory")], findings
        entries, cd_size = struct.unpack("<HI", tail[pos + 10:pos + 16])
        zip64 = entries == 0xFFFF or cd_size == 0xFFFFFFFF
        if not zip64 and (cd_size > 64 * 1024**2 or entries > max_members):
            return [Check("zip_directory", "unknown", "Central directory exceeds limits")], findings
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            members = z.infolist()
    except (zipfile.BadZipFile, OSError, ValueError, EOFError, NotImplementedError, struct.error) as exc:
        return [Check("zip_members", "unknown", f"Could not read archive directory: {str(exc)[:120]}")], findings
    if len(members) > max_members:
        return [Check("zip_members", "unknown", f"More than {max_members} entries")], findings

    names = [m.filename for m in members]
    torch = any(re.search(r"(?:^|/)(?:data|constants)\.pkl$", n) for n in names)
    keras = "config.json" in names and ("metadata.json" in names or "model.weights.h5" in names)
    kind = "torch" if torch else "keras" if keras else "npz" if names and all(n.endswith(".npy") for n in names) else "zip"
    seen = set()
    budget = pickle_budget
    inspected = uninspected = 0
    pickled = []
    notes = []

    for info in members:
        member = info.filename
        label = f"{name}!{member}"
        if member.casefold() in seen or ":" in member:
            findings.append(Finding("AMBIGUOUS_ARCHIVE_PATH", "high", name, "Repeated or ambiguous member name", member[:160]))
        seen.add(member.casefold())
        parts = PurePosixPath(member).parts
        if member.startswith(("/", "\\")) or ".." in parts or "\\" in member:
            findings.append(Finding("ARCHIVE_PATH_TRAVERSAL", "high", name, "Unsafe archive member path", member[:160]))
        if ((info.external_attr >> 16) & 0o170000) == 0o120000:
            findings.append(Finding("ARCHIVE_SYMLINK", "high", name, "Archive contains a symbolic link", member[:160]))
        if info.is_dir():
            continue
        lower = member.lower()
        is_pickle = lower.endswith((".pkl", ".pickle")) or member.endswith("/data.pkl")
        is_npy = lower.endswith(".npy")
        is_config = keras and member == "config.json"
        is_h5 = lower.endswith((".h5", ".hdf5"))
        inert = (torch and bool(TORCH_INERT.search(member))) or (keras and member == "metadata.json")
        if inert and not info.flag_bits & 1:
            inspected += 1
            continue
        if lower.endswith(CODE_SUFFIX):
            if torch and lower.endswith(".py") and "/code/" in "/" + member:
                findings.append(Finding("TORCHSCRIPT_CODE", "medium", name, "TorchScript code runs when the model is loaded",
                                        member[:160]))
            else:
                findings.append(Finding("ARCHIVE_CODE", "high", name, "Executable archive member", member[:160]))
            uninspected += 1
            continue
        want = 1_100_000 if is_npy else min(limit, 16 * 1024**2) if (is_config or is_h5) else min(budget, info.file_size)
        if not (is_pickle or is_npy or is_config or is_h5):
            want = min(4096, info.file_size)
        try:
            local, data, truncated = _raw(f, info, want)
        except Unsupported as exc:
            notes.append(f"{member[:60]}: {exc}")
            uninspected += 1
            continue
        except (ValueError, OSError, zlib.error) as exc:
            findings.append(Finding("INVALID_ARCHIVE_MEMBER", "high", name, "Member cannot be read as declared",
                                    f"{member[:80]}: {str(exc)[:60]}"))
            uninspected += 1
            continue
        if _decode_name(local, info.flag_bits) != info.orig_filename:
            findings.append(Finding("ZIP_HEADER_MISMATCH", "high", name,
                                    "Local and central file names differ, so parsers can disagree about contents",
                                    f"{_decode_name(local, info.flag_bits)[:70]} vs {member[:70]}"))
        if not is_pickle and not (is_npy or is_config or is_h5) and len(data) >= 2 and data[0] == 0x80 \
                and data[1] <= 5 and not (torch and TORCH_INERT.search(member)):
            is_pickle = True
            try:
                local, data, truncated = _raw(f, info, min(budget, info.file_size))
            except (Unsupported, ValueError, OSError, zlib.error):
                uninspected += 1
                continue
        parsed = False
        if is_pickle:
            if truncated:
                checks.append(Check("pickle_opcodes", "unknown", f"{member[:80]} exceeds pickle budget"))
                uninspected += 1
                pickled.append(member)
                continue
            budget -= len(data)
            sub_checks, sub = pickles.inspect_pickle(io.BytesIO(data), label, len(data) + 1, len(data))
            checks += sub_checks
            findings += sub
            pickled.append(member)
            parsed = all(c.status == "pass" for c in sub_checks)
        elif is_npy:
            sub_checks, sub = inspect_npy(data, info.file_size, label, lambda off, d=data: io.BytesIO(d[off:]), limit)
            checks += sub_checks
            findings += sub
            parsed = not any(c.status == "unknown" for c in sub_checks)
        elif is_config:
            try:
                keras_config(json.loads(data), label, findings)
                checks.append(Check("keras_config", "pass", "Keras configuration walked for code and imports"))
                parsed = not truncated
            except (ValueError, RecursionError) as exc:
                checks.append(Check("keras_config", "fail", "Malformed Keras configuration"))
                findings.append(Finding("INVALID_STRUCTURE", "high", label, "Invalid Keras config.json", str(exc)[:120]))
        elif is_h5:
            keras_bytes(data, label, findings)
        if info.flag_bits & 1:
            if parsed:
                findings.append(Finding("ZIP_FLAG_ANOMALY", "high", name,
                                        "Member marked encrypted is plaintext; loaders that ignore the flag will read it",
                                        member[:160]))
            else:
                checks.append(Check("zip_encryption", "unknown", f"Encrypted entry: {member[:120]}"))
        if parsed:
            inspected += 1
        else:
            uninspected += 1
    if pickled:
        findings.append(Finding("ARCHIVED_PICKLE", "medium", name, "Archive holds pickle data", ", ".join(pickled)[:160]))
    detail = f"{kind} archive, {len(members)} entries; {inspected} inspected, {uninspected} not inspected"
    if notes:
        detail += ". " + "; ".join(notes)[:120]
    checks.append(Check("zip_members", "pass" if not uninspected else "unknown", detail))
    return checks, findings


# ---------------------------------------------------------------- Keras
UNSAFE_KERAS_FUNCTIONS = {"enable_unsafe_deserialization", "get_file", "load_model"}


def keras_config(obj, path, findings, depth=0):
    if depth > 200:
        raise RecursionError("Keras configuration nested too deeply")
    if isinstance(obj, list):
        for x in obj:
            keras_config(x, path, findings, depth + 1)
        return
    if isinstance(obj, str):
        if obj in UNSAFE_KERAS_FUNCTIONS:
            findings.append(Finding("KERAS_UNSAFE_FUNCTION", "critical", path,
                                    "Keras configuration references a function that disables safe loading or fetches code", obj))
        return
    if not isinstance(obj, dict):
        return
    cls, module = obj.get("class_name"), obj.get("module")
    if cls == "Lambda":
        findings.append(Finding("KERAS_LAMBDA_LAYER", "high", path, "Lambda layer can carry executable Python code",
                                str(obj.get("config", {}).get("name", ""))[:80] if isinstance(obj.get("config"), dict) else ""))
    if cls in ("TFOpLambda", "SlicingOpLambda") and isinstance(obj.get("config"), dict):
        fn = str(obj["config"].get("function", ""))
        if re.search(r"(?:^|\.)(?:io|gfile|py_function|numpy_function|py_func|write_file|read_file|load_op_library"
                     r"|load_library|run_functions_eagerly)(?:\.|$)", fn):
            findings.append(Finding("KERAS_TF_OP", "high", path, "TensorFlow operation layer reaches files or Python code",
                                    fn[:120]))
    if cls == "__lambda__" or obj.get("function_type") == "lambda":
        findings.append(Finding("KERAS_SERIALIZED_CODE", "high", path, "Serialized Python bytecode in Keras configuration"))
    if isinstance(module, str) and module and not (module == "keras" or module.startswith(("keras.", "tf_keras"))):
        target = obj.get("config") if cls == "function" and isinstance(obj.get("config"), str) else str(cls)
        if pickles.classify(module, target) == "dangerous":
            findings.append(Finding("KERAS_ARBITRARY_IMPORT", "critical", path,
                                    "Keras configuration imports a dangerous callable", f"{module}.{target}"[:160]))
        else:
            findings.append(Finding("KERAS_CUSTOM_OBJECT", "medium", path,
                                    "Keras configuration imports code outside Keras", f"{module}.{target}"[:160]))
    for value in obj.values():
        keras_config(value, path, findings, depth + 1)


LAMBDA_BYTES = re.compile(rb'"class_name"\s*:\s*"Lambda"|"function_type"\s*:\s*"lambda"|"__lambda__"')


def keras_bytes(data: bytes, path: str, findings: list) -> bool:
    """Find and walk Keras JSON stored as HDF5 attributes. Returns True if a configuration was parsed."""
    parsed = False
    decoder = json.JSONDecoder()
    for m in re.finditer(rb'\{"(?:class_name|module)"\s*:', data):
        try:
            obj, _ = decoder.raw_decode(data[m.start():m.start() + 16 * 1024**2].decode("utf-8", "replace"))
        except ValueError:
            continue
        keras_config(obj, path, findings)
        parsed = True
    if not parsed and LAMBDA_BYTES.search(data):
        findings.append(Finding("KERAS_LAMBDA_LAYER", "high", path, "Lambda layer can carry executable Python code"))
    return parsed


def inspect_hdf5(f, path: str, size: int, findings: list, cap: int = 2 * 1024**3) -> Check:
    """Scan an HDF5 file's bytes for Keras configurations. The HDF5 structure itself is not parsed."""
    found: list[Finding] = []
    configs = 0
    overlap = b""
    read = 0
    f.seek(0)
    while read < min(size, cap):
        chunk = f.read(min(8 * 1024**2, cap - read))
        if not chunk:
            break
        read += len(chunk)
        window = overlap + chunk
        if b'"class_name"' in window or b"__lambda__" in window:
            configs += keras_bytes(window, path, found)
        overlap = chunk[-65536:]
    unique = {(x.id, x.evidence): x for x in found}
    findings.extend(unique.values())
    scope = "whole file" if read >= size else f"first {read} bytes"
    return Check("hdf5_keras", "unknown",
                 f"HDF5 structure not parsed. Byte scan of {scope} found {configs} Keras configuration(s)")
