"""Symbolic pickle analysis. Opcodes are simulated on a model stack; nothing is imported or called.

The analysis follows what ``pickle.load`` would do instruction by instruction, so it
sees imports reached through the memo, calls on computed objects, payloads placed
before a deliberately broken instruction, and pickles concatenated in one file.
Every imported name is classified against a short list of globals that common
model files need. Anything else is reported.
"""
from __future__ import annotations

import io
import pickletools
import re
import struct
import warnings
from dataclasses import dataclass, field
from typing import ClassVar

from .report import Check, Finding


class Limit(Exception):
    pass


# Globals that PyTorch, NumPy and plain-Python model files commonly import.
# Constructing these with attacker-chosen arguments does not run code.
SAFE = {
    "collections OrderedDict", "collections defaultdict", "collections Counter", "collections deque",
    "torch._utils _rebuild_tensor", "torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_tensor_v3",
    "torch._utils _rebuild_parameter", "torch._utils _rebuild_parameter_with_state",
    "torch._utils _rebuild_device_tensor_from_numpy", "torch._utils _rebuild_qtensor",
    "torch._utils _rebuild_sparse_tensor", "torch._utils _rebuild_meta_tensor_no_storage",
    "torch._utils _rebuild_wrapper_subclass", "torch._utils _rebuild_nested_tensor",
    "torch._tensor _rebuild_from_type_v2", "torch._tensor _rebuild_from_type",
    "torch device", "torch Size", "torch Tensor", "torch.nn.parameter Parameter",
    "torch.nn.parameter UninitializedParameter", "torch.nn.parameter Buffer",
    "torch.serialization _get_layout", "torch _utils._rebuild_tensor_v2",
    "numpy.core.multiarray _reconstruct", "numpy._core.multiarray _reconstruct",
    "numpy.core.multiarray scalar", "numpy._core.multiarray scalar", "numpy ndarray", "numpy dtype",
    "numpy.core.numeric _frombuffer", "numpy._core.numeric _frombuffer",
    "numpy.random._pickle __bit_generator_ctor", "numpy.random._pickle __randomstate_ctor",
    "numpy.random._pickle __generator_ctor",
    "_codecs encode", "copyreg _reconstructor", "copy_reg _reconstructor",
    "io BytesIO", "_io BytesIO", "datetime datetime", "datetime date", "datetime timedelta",
    "datetime timezone", "decimal Decimal", "fractions Fraction", "uuid UUID", "pathlib PosixPath",
    "pathlib WindowsPath", "pathlib PurePosixPath", "pathlib PureWindowsPath", "argparse Namespace",
    "types SimpleNamespace", "joblib.numpy_pickle NumpyArrayWrapper",
}
JOBLIB_WRAPPER = ("joblib.numpy_pickle", "NumpyArrayWrapper")
SAFE_BUILTINS = {"set", "frozenset", "slice", "complex", "bytearray", "bytes", "int", "float", "str", "list",
                 "dict", "tuple", "range", "bool", "object", "NoneType", "Ellipsis", "NotImplemented",
                 }
TORCH_DTYPES = {"float32", "float", "float64", "double", "float16", "half", "bfloat16", "int8", "uint8", "int16",
                "short", "int32", "int", "int64", "long", "bool", "complex64", "complex128", "cfloat", "cdouble",
                "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "uint16", "uint32", "uint64",
                "qint8", "quint8", "qint32", "quint4x2", "contiguous_format", "channels_last", "preserve_format",
                "strided", "sparse_coo"}

# Modules whose functions can run commands, load code, touch files or the network.
DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "_posixsubprocess", "_winapi", "pty", "sys", "importlib", "imp",
    "runpy", "marshal", "ctypes", "_ctypes", "socket", "_socket", "ssl", "shutil", "webbrowser", "code",
    "codeop", "pdb", "bdb", "timeit", "cProfile", "profile", "_lsprof", "trace", "pickle", "_pickle",
    "cPickle", "dill", "cloudpickle", "shelve", "dbm", "multiprocessing", "concurrent", "threading",
    "_thread", "thread", "asyncio", "signal", "http", "urllib", "urllib2", "urllib3", "httplib", "requests",
    "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib", "poplib", "imaplib", "nntplib", "xmlrpc",
    "socketserver", "select", "selectors", "mmap", "tempfile", "glob", "zipimport", "pkgutil", "site",
    "sysconfig", "distutils", "setuptools", "pip", "ensurepip", "venv", "IPython", "idlelib", "lib2to3",
    "logging.config", "pydoc", "doctest", "test", "inspect", "types", "gc", "platform", "uuid", "_osx_support",
    "_aix_support", "tarfile", "zipfile", "sqlite3", "cgi", "cgitb", "wsgiref", "builtins", "__builtin__",
    "operator", "functools", "codecs", "_io", "io", "jinja2", "yaml", "joblib", "commands", "popen2",
    "posixpath", "ntpath", "fcntl", "resource", "pwd", "grp", "crypt", "spwd", "termios", "tty",
    "readline", "rlcompleter", "atexit", "faulthandler", "tracemalloc", "sched", "unittest",
    "numpy.f2py", "numpy.distutils", "numpy.testing", "numpy.ctypeslib", "numpy.lib.npyio",
    "torch.hub", "torch.serialization", "torch.jit", "torch.package", "torch._inductor", "torch._dynamo",
    "torch.utils.cpp_extension", "torch.distributed", "_operator", "_functools", "_imp", "_frozen_importlib",
    "_frozen_importlib_external", "_signal", "_multiprocessing", "_subprocess", "_pyio", "_sitebuiltins",
    "numpy.lib.format", "pandas.io.pickle", "_bz2", "_lzma", "_sqlite3", "_ssl", "_posixshmem", "_winreg", "winreg",
    "tensorflow.io", "tensorflow.python.io", "tensorflow.python.ops.gen_io_ops", "keras.utils",
    "nturl2path", "pathlib", "linecache", "fileinput", "filecmp", "dbm", "smtpd", "asynchat", "asyncore",
}
# Names in otherwise ordinary modules that load code or call arbitrary callables.
DANGEROUS_NAMES = {"eval", "exec", "execfile", "compile", "open", "__import__", "getattr", "setattr", "delattr",
                   "globals", "locals", "vars", "input", "breakpoint", "help", "apply", "reload", "file",
                   "load", "loads", "system", "popen", "spawn", "call", "check_output", "run", "read_pickle",
                   "load_model", "from_pretrained", "load_state_dict_from_url", "urlopen", "unsafe_load",
                   "full_load", "load_library", "load_op_library", "write_file", "py_func", "numpy_function"}
DANGEROUS_PAIRS = {"torch.storage _load_from_bytes", "torch.serialization load", "torch.serialization _load",
                   "torch.jit load", "torch _load_global_deps", "copyreg add_extension"}
DUNDER = re.compile(r"(?:^|\.)__\w+__(?:\.|$)")


def classify(module: str, name: str) -> str:
    """Return 'safe', 'dangerous' or 'unknown' for an imported global."""
    module, name = str(module), str(name)
    if f"{module} {name}" in SAFE:
        return "safe"
    if f"{module} {name}" in DANGEROUS_PAIRS:
        return "dangerous"
    if module in ("copyreg", "copy_reg") and name in ("__newobj__", "__newobj_ex__", "_reconstructor"):
        return "safe"
    if module in ("builtins", "__builtin__"):
        return "safe" if name in SAFE_BUILTINS else "dangerous" if name in DANGEROUS_NAMES or "." in name else "unknown"
    if DUNDER.search(name) or name.startswith("__") and not name.startswith("__pyx_unpickle_") and name not in ("__bit_generator_ctor", "__randomstate_ctor",
                                                                      "__generator_ctor", "__newobj__", "__newobj_ex__"):
        return "dangerous"
    attrs = name.split(".")
    if any(a in DANGEROUS_MODULES for a in attrs[:-1]):
        return "dangerous"
    parts = (module + "." + ".".join(attrs[:-1])).rstrip(".").split(".") if len(attrs) > 1 else module.split(".")
    for i in range(1, len(parts) + 1):
        if ".".join(parts[:i]) in DANGEROUS_MODULES:
            return "dangerous"
    if " ".join([".".join(parts), attrs[-1]]) in DANGEROUS_PAIRS:
        return "dangerous"
    if module == "torch" and (name.endswith("Storage") or name in TORCH_DTYPES):
        return "safe"
    if module in ("numpy.dtypes",) and name.endswith("DType"):
        return "safe"
    if module.startswith("torch.nn.modules.") and name[:1].isupper() and "." not in name:
        return "safe"
    if name.split(".")[-1] in DANGEROUS_NAMES:
        return "dangerous"
    return "unknown"


@dataclass(frozen=True)
class Global:
    module: str
    name: str
    kind: ClassVar[str] = "global"
    data: ClassVar[None] = None

    def __str__(self):
        return f"{self.module}.{self.name}"


@dataclass(eq=False)
class Value:
    kind: str = "object"   # object, str, bytes, int, tuple, dict, call, mark, persistent
    data: object = None
    args: object = None
    state: object = None


MARK = Value("mark")


@dataclass
class Stream:
    start: int
    embedded: bool = False
    globals: list = field(default_factory=list)
    calls: int = 0
    complete: bool = False
    error: str = ""
    result: object = None


class BoundedReader(io.RawIOBase):
    """Refuse reads that would exceed the remaining byte budget before allocating them."""

    def __init__(self, f, budget, end):
        self.f, self.left, self.end = f, budget, end

    def skip(self, n):
        """Move past data a loader reads outside the pickle machine without reading it."""
        if n < 0 or self.f.tell() + n > self.end:
            raise ValueError("Inline array data truncated")
        self.f.seek(n, 1)

    def readable(self):
        return True

    def read(self, n=-1):
        if n is None or n < 0 or n > self.left:
            raise Limit("Pickle inspection budget exceeded")
        data = self.f.read(n)
        self.left -= len(data)
        return data

    def readline(self, limit=-1):
        line = self.f.readline(self.left + 1)
        if len(line) > self.left:
            raise Limit("Pickle inspection budget exceeded")
        self.left -= len(line)
        return line

    def tell(self):
        return self.f.tell()


LEGACY_TORCH_MAGIC = 0x1950A86A20F9469CFC6C
STRINGS = {"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}
BYTES = {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
CONSTS = {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "NONE",
          "NEWTRUE", "NEWFALSE"}


class Analysis:
    def __init__(self, name, max_ops=1_000_000, depth=0):
        self.name = name
        self.max_ops = max_ops
        self.depth = depth
        self.streams: list[Stream] = []
        self.findings: list[Finding] = []
        self.unknown: dict[str, int] = {}
        self.dangerous: list[str] = []
        self.ops = 0
        self.legacy_torch = False
        self.trailing = 0
        self.persistent = 0

    def issue(self, ident, severity, message, evidence=""):
        key = (ident, evidence)
        if key not in {(f.id, f.evidence) for f in self.findings}:
            self.findings.append(Finding(ident, severity, self.name, message, evidence[:160]))

    def note_global(self, stream, g):
        stream.globals.append(str(g))
        verdict = classify(g.module, g.name)
        if verdict == "dangerous":
            self.dangerous.append(str(g))
            self.issue("DANGEROUS_PICKLE_GLOBAL", "critical",
                       "Pickle imports a callable that can run code, load code or reach files or the network", str(g))
        elif verdict == "unknown":
            self.unknown[str(g)] = self.unknown.get(str(g), 0) + 1

    def nested(self, value):
        if value.kind == "bytes" and isinstance(value.data, (bytes, bytearray)) and len(value.data) > 2 \
                and value.data[0] == 0x80 and value.data[1] <= 5 and self.depth < 3:
            inner = Analysis(self.name + " (embedded pickle)", self.max_ops, self.depth + 1)
            try:
                inner.run(io.BytesIO(bytes(value.data)), len(value.data))
            except Limit:
                return
            for f in inner.findings:
                self.issue(f.id, f.severity, f.message + " (in an embedded pickle)", f.evidence)

    def call(self, stream, func, args):
        stream.calls += 1
        if isinstance(func, Global):
            for a in (args.data if args.kind == "tuple" and isinstance(args.data, list) else []):
                self.nested(a)
            if (func.module, func.name) == ("_codecs", "encode") and args.kind == "tuple" and args.data and \
                    args.data[0].kind == "str":
                try:
                    return Value("bytes", args.data[0].data.encode("latin-1"))
                except (UnicodeEncodeError, AttributeError):
                    pass
            return Value("call", func, args)
        self.issue("INDIRECT_PICKLE_CALL", "high",
                   "Pickle calls an object it computed instead of an imported global", describe(func))
        return Value("call", func)

    def joblib_array(self, reader, wrapper, state):
        """joblib writes array bytes, or a protocol 5 pickle for object arrays, right after the wrapper."""
        fields = state.data
        dtype, shape = fields.get("dtype"), fields.get("shape")
        if not (isinstance(dtype, Value) and dtype.kind == "call" and isinstance(dtype.args, Value)
                and dtype.args.kind == "tuple" and dtype.args.data and dtype.args.data[0].kind == "str"
                and isinstance(shape, Value) and shape.kind == "tuple"
                and all(isinstance(x, Value) and x.kind == "int" and x.data >= 0 for x in shape.data)):
            raise ValueError("Unrecognised joblib array header")
        descr = dtype.args.data[0].data
        region = reader.tell()
        if descr.lstrip("<>|=").startswith("O"):
            self.stream(reader, region, embedded=True)
            return
        m = re.fullmatch(r"[<>|=]?[a-zA-Z?](\d+)", descr)
        size = dtype.state.data[5].data if isinstance(dtype.state, Value) and dtype.state.kind == "tuple" and \
            len(dtype.state.data) > 5 and dtype.state.data[5].kind == "int" and dtype.state.data[5].data > 0 else \
            int(m[1]) if m else None
        if size is None:
            raise ValueError("Unsized joblib array dtype")
        if "numpy_array_alignment_bytes" in fields:
            pad = reader.read(1)
            if len(pad) != 1:
                raise ValueError("Missing joblib padding")
            reader.skip(pad[0])
        count = 1
        for x in shape.data:
            count *= x.data
        reader.skip(count * size)
        self.hidden_instructions(reader.f, region, reader.tell() - region)

    def hidden_instructions(self, f, start, length):
        """Plain pickle.load would read joblib's array bytes as instructions. Check that reading too."""
        here = f.tell()
        try:
            f.seek(start)
            data = f.read(min(length, 16 * 1024**2))
        finally:
            f.seek(here)
        shadow = Analysis(self.name, 100_000, self.depth + 1)
        try:
            shadow.run(io.BytesIO(data), len(data))
        except Limit:
            return
        for x in shadow.findings:
            if x.severity == "critical" or x.id == "INDIRECT_PICKLE_CALL":
                self.issue(x.id, "critical", x.message + " (in bytes joblib treats as array data)", x.evidence)

    def stream(self, reader, start, embedded=False):
        st = Stream(start, embedded)
        self.streams.append(st)
        stack: list = []
        memo: dict = {}

        def pop():
            if not stack:
                raise ValueError("stack underflow")
            return stack.pop()

        def pop_mark():
            items = []
            while True:
                v = pop()
                if v is MARK:
                    items.reverse()
                    return items
                items.append(v)

        for op, arg, pos in pickletools.genops(reader):
            self.ops += 1
            if self.ops > self.max_ops:
                raise Limit("Pickle instruction budget exceeded")
            n = op.name
            if n in ("PROTO", "FRAME"):
                continue
            if n == "STOP":
                st.result = stack[-1] if stack else None
                st.complete = True
                return st
            if n in STRINGS:
                stack.append(Value("str", arg if isinstance(arg, str) else str(arg)))
            elif n in BYTES:
                stack.append(Value("bytes", arg))
            elif n in CONSTS:
                stack.append(Value("int", arg) if isinstance(arg, int) and not isinstance(arg, bool) else Value())
            elif n == "MARK":
                stack.append(MARK)
            elif n == "EMPTY_TUPLE":
                stack.append(Value("tuple", []))
            elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
                k = int(n[-1])
                items = [pop() for _ in range(k)][::-1]
                stack.append(Value("tuple", items))
            elif n == "TUPLE":
                stack.append(Value("tuple", pop_mark()))
            elif n == "EMPTY_DICT":
                stack.append(Value("dict", {}))
            elif n in ("EMPTY_LIST", "EMPTY_SET", "NEXT_BUFFER"):
                stack.append(Value())
            elif n == "DICT":
                items = pop_mark()
                stack.append(Value("dict", {k.data: v for k, v in zip(items[::2], items[1::2])
                                            if isinstance(k, Value) and k.kind == "str"}))
            elif n in ("LIST", "FROZENSET"):
                pop_mark()
                stack.append(Value())
            elif n in ("APPEND", "SETITEM", "SETITEMS", "APPENDS", "ADDITEMS"):
                if n == "APPEND":
                    pop()
                    pairs = []
                elif n == "SETITEM":
                    v, k = pop(), pop()
                    pairs = [(k, v)]
                else:
                    items = pop_mark()
                    pairs = list(zip(items[::2], items[1::2])) if n == "SETITEMS" else []
                if not stack:
                    raise ValueError("stack underflow")
                target = stack[-1]
                if isinstance(target, Value) and target.kind == "dict" and len(target.data) < 4096:
                    for k, v in pairs:
                        if isinstance(k, Value) and k.kind == "str":
                            target.data[k.data] = v
            elif n == "POP":
                pop()
            elif n == "POP_MARK":
                pop_mark()
            elif n == "DUP":
                if not stack:
                    raise ValueError("stack underflow")
                stack.append(stack[-1])
            elif n == "READONLY_BUFFER":
                if not stack:
                    raise ValueError("stack underflow")
            elif n in ("PUT", "BINPUT", "LONG_BINPUT"):
                if not stack:
                    raise ValueError("stack underflow")
                memo[int(arg)] = stack[-1]
            elif n == "MEMOIZE":
                if not stack:
                    raise ValueError("stack underflow")
                memo[len(memo)] = stack[-1]
            elif n in ("GET", "BINGET", "LONG_BINGET"):
                if int(arg) not in memo:
                    raise ValueError("memo key missing")
                stack.append(memo[int(arg)])
            elif n in ("GLOBAL", "INST"):
                module, _, name = str(arg).partition(" ")
                g = Global(module, name)
                self.note_global(st, g)
                if n == "INST":
                    stack.append(self.call(st, g, Value("tuple", pop_mark())))
                else:
                    stack.append(g)
            elif n == "STACK_GLOBAL":
                name, module = pop(), pop()
                if module.kind == "str" and name.kind == "str":
                    g = Global(module.data, name.data)
                    self.note_global(st, g)
                    stack.append(g)
                else:
                    self.issue("DYNAMIC_PICKLE_IMPORT", "critical", "Pickle imports a name computed at load time",
                               f"{describe(module)} {describe(name)}")
                    st.globals.append("dynamic")
                    stack.append(Value("call"))
            elif n in ("EXT1", "EXT2", "EXT4"):
                self.issue("PICKLE_EXTENSION_CODE", "high",
                           "Pickle imports through the copyreg extension registry", f"code {arg}")
                st.globals.append(f"extension {arg}")
                stack.append(Value("call"))
            elif n == "REDUCE":
                args, func = pop(), pop()
                stack.append(self.call(st, func, args))
            elif n == "OBJ":
                items = pop_mark()
                if not items:
                    raise ValueError("OBJ without class")
                stack.append(self.call(st, items[0], Value("tuple", items[1:])))
            elif n == "NEWOBJ":
                args, cls = pop(), pop()
                stack.append(self.call(st, cls, args))
            elif n == "NEWOBJ_EX":
                _, args, cls = pop(), pop(), pop()
                stack.append(self.call(st, cls, args))
            elif n == "BUILD":
                state = pop()
                if not stack:
                    raise ValueError("stack underflow")
                target = stack[-1]
                if isinstance(target, Global):
                    self.issue("PICKLE_STATE_ON_GLOBAL", "high",
                               "Pickle sets state directly on an imported object", str(target))
                elif isinstance(target, Value) and target.kind == "call":
                    target.state = state
                    if isinstance(target.data, Global) and (target.data.module, target.data.name) == JOBLIB_WRAPPER \
                            and isinstance(state, Value) and state.kind == "dict":
                        self.joblib_array(reader, target, state)
            elif n == "PERSID":
                self.persistent += 1
                stack.append(Value("persistent"))
            elif n == "BINPERSID":
                pop()
                self.persistent += 1
                stack.append(Value("persistent"))
            else:
                raise ValueError(f"unhandled opcode {n}")
        raise ValueError("pickle ended without STOP")

    def run(self, f, size, budget=None):
        """Analyse every pickle stream in the first size bytes of f, reading at most budget bytes."""
        start = f.tell()
        reader = BoundedReader(f, min(size, budget or size), start + size)
        while True:
            pos = f.tell()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    st = self.stream(reader, pos)
            except Limit:
                raise
            except (ValueError, EOFError, UnicodeDecodeError, OverflowError, IndexError, MemoryError,
                    KeyError, TypeError, struct.error) as exc:
                self.streams[-1].error = f"{type(exc).__name__}: {str(exc)[:100]}"
                return
            first = self.streams[0].result
            top = [x for x in self.streams if not x.embedded]
            if len(top) == 1 and isinstance(first, Value) and first.kind == "int" \
                    and first.data == LEGACY_TORCH_MAGIC:
                self.legacy_torch = True
            if self.legacy_torch and len(top) == 5:
                self.trailing = size - (f.tell() - start)
                return
            here = f.tell()
            left = size - (here - start)
            if left <= 0:
                return
            peek = f.read(2)
            f.seek(here)
            if len(peek) == 2 and peek[0] == 0x80 and peek[1] <= 5:
                continue
            self.trailing = left
            return


def describe(v):
    if isinstance(v, Global):
        return str(v)
    if isinstance(v, Value):
        if v.kind == "call" and isinstance(v.data, Global):
            return f"result of {v.data}"
        if v.kind == "str":
            return repr(v.data)[:60]
        return v.kind
    return type(v).__name__


COMPRESSED = ((b"\x1f\x8b", "gzip"), (b"BZh", "bz2"), (b"\xfd7zXZ\x00", "xz"), (b"\x5d\x00\x00", "lzma"))


def _decompress(f, size, limit):
    """Return (data, codec) for a zlib, gzip, bz2 or xz stream (as joblib writes), else (None, None)."""
    import bz2
    import lzma
    import zlib
    start = f.tell()
    head = f.read(6)
    f.seek(start)
    codec = next((c for magic, c in COMPRESSED if head.startswith(magic)), None)
    if codec is None and len(head) >= 2 and head[0] & 0x0F == 8 and (head[0] << 8 | head[1]) % 31 == 0:
        codec = "zlib"
    if codec is None:
        return None, None
    d = {"zlib": lambda: zlib.decompressobj(), "gzip": lambda: zlib.decompressobj(31),
         "bz2": bz2.BZ2Decompressor, "xz": lzma.LZMADecompressor, "lzma": lzma.LZMADecompressor}[codec]()
    out = bytearray()
    left = size
    try:
        while left:
            chunk = f.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)
            if codec in ("zlib", "gzip"):
                out += d.decompress(chunk, limit + 1 - len(out))
                if d.unconsumed_tail:
                    raise Limit("Decompressed pickle exceeds inspection budget")
            else:
                out += d.decompress(chunk, limit + 1 - len(out))
            if len(out) > limit:
                raise Limit("Decompressed pickle exceeds inspection budget")
            if getattr(d, "eof", False):
                break
    except (zlib.error, OSError, EOFError, lzma.LZMAError) as exc:
        raise ValueError(f"{codec} stream invalid: {exc}") from exc
    return bytes(out), codec


def inspect_pickle(f, name: str, limit: int, size: int):
    """Return checks and findings for a pickle-derived file or archive member."""
    start = f.tell()
    try:
        data, codec = _decompress(f, size, limit)
    except Limit as exc:
        return [Check("pickle_opcodes", "unknown", str(exc))], [
            Finding("UNSAFE_SERIALIZATION", "high", name, "Compressed pickle could not be analysed in full")]
    except ValueError:
        data, codec = None, None
        f.seek(start)
    if data is not None:
        checks, findings = inspect_pickle(io.BytesIO(data), name, limit, len(data))
        for c in checks:
            c.detail = f"{codec}-compressed. " + c.detail
        return checks, findings
    a = Analysis(name)
    try:
        a.run(f, size, limit)
    except Limit as exc:
        if a.streams and not a.streams[-1].complete:
            a.streams[-1].error = ""
        return [Check("pickle_opcodes", "unknown", f"{exc}. Analysis incomplete")], finish(a, name, False)
    return finalize(a, name)


def finalize(a, name):
    complete = bool(a.streams) and all(s.complete for s in a.streams)
    findings = finish(a, name, complete)
    globals_seen = sum(len(s.globals) for s in a.streams)
    calls = sum(s.calls for s in a.streams)
    detail = (f"{len(a.streams)} pickle stream(s), {globals_seen} imports, {calls} calls"
              + (", legacy torch layout" if a.legacy_torch else ""))
    if not a.streams or not a.streams[0].complete and not a.streams[0].globals and not a.findings:
        return [Check("pickle_opcodes", "unknown", "Cannot parse pickle: " + (a.streams[0].error if a.streams else "empty"))], findings
    status = "pass" if complete else "unknown"
    if not complete:
        detail += ". Stream ends in an invalid instruction"
    return [Check("pickle_opcodes", status, detail)], findings


def finish(a, name, complete):
    findings = list(a.findings)
    broken = [s for s in a.streams if not s.complete]
    if broken and broken[-1].error:
        risky = bool(a.dangerous or a.unknown or any(f.severity in ("high", "critical") for f in findings))
        findings.append(Finding("MALFORMED_PICKLE", "high" if risky else "medium", name,
                                "Pickle is malformed after instructions a loader would already have run",
                                broken[-1].error))
    top = [s for s in a.streams if not s.embedded]
    if len(top) > 1 and not a.legacy_torch:
        findings.append(Finding("MULTIPLE_PICKLES", "medium", name,
                                "File holds several concatenated pickles; all were analysed", str(len(top))))
    if a.trailing and not a.legacy_torch:
        findings.append(Finding("TRAILING_DATA", "medium", name, "Bytes follow the final pickle", f"{a.trailing} bytes"))
    if a.unknown:
        names = sorted(a.unknown)
        findings.append(Finding("UNRECOGNIZED_PICKLE_GLOBAL", "medium", name,
                                "Pickle imports globals outside the reviewed allowlist", ", ".join(names[:8])[:160]))
    severe = any(f.severity in ("high", "critical") for f in findings)
    if complete and not severe and not a.persistent and not any(s.globals for s in a.streams):
        findings.insert(0, Finding("UNSAFE_SERIALIZATION", "info", name,
                                   "Pickle has no imports or persistent references, so loading it cannot call code"))
        return findings
    findings.insert(0, Finding("UNSAFE_SERIALIZATION", "high" if severe or not complete else "medium", name,
                               "Pickle-derived format can run code when loaded. Load only with a restricted unpickler"
                               if not severe else "Pickle-derived format with code-execution indicators. Do not load"))
    return findings
