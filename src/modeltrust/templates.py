"""Static checks for Jinja chat templates. Templates are tokenized and never rendered.

Only code inside ``{{ }}`` and ``{% %}`` is examined. Constant string expressions are
folded so that names built from pieces, such as ``'_'*2 ~ 'class' ~ '_'*2`` or
``['_', '_', 'globals', '_', '_']|join``, are seen in their final form.
"""
from __future__ import annotations

import codecs
import hashlib
import re

from .report import Finding

REGION = re.compile(r"\{#.*?#\}|\{%-?\s*raw\s*-?%\}.*?\{%-?\s*endraw\s*-?%\}|\{\{(.*?)\}\}|\{%(.*?)%\}", re.S)
TOKEN = re.compile(r"""\s*(?:(?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(?P<num>\d+(?:\.\d+)?)"""
                   r"""|(?P<name>[A-Za-z_]\w*)|(?P<op>\*\*|//|==|!=|<=|>=|[-+*/%~|.,()\[\]{}:<>=!]))""", re.S)
DUNDER = re.compile(r"__\w+__")
ESCAPED_UNDERSCORE = re.compile(r"\\x5[fF]|\\u005[fF]|\\U0000005[fF]|\\137")
PRINTABLE_ESCAPE = re.compile(r"\\x[2-7][0-9a-fA-F]|\\u00[2-7][0-9a-fA-F]")
CODE_CALLS = {"popen", "subprocess", "import_module", "eval", "exec", "system", "check_output", "getattr",
              "compile", "__import__", "setattr", "globals", "locals"}
INTROSPECTION = {"mro", "subclasses", "func_globals", "f_globals", "f_locals", "gi_frame", "cr_frame", "tb_frame",
                 "f_back", "gi_code", "co_code", "func_code", "f_builtins"}
JINJA_GLOBALS = {"cycler", "joiner", "lipsum", "url_for", "get_flashed_messages", "request", "config", "self", "g",
                 "session"}
STRING_METHODS = {"strip", "lstrip", "rstrip", "split", "rsplit", "join", "replace", "startswith", "endswith",
                  "lower", "upper", "title", "capitalize", "format", "count", "find", "rfind", "splitlines",
                  "partition", "rpartition", "zfill", "center", "ljust", "rjust", "casefold", "removeprefix",
                  "removesuffix", "index", "isdigit", "isalpha", "isspace", "isupper", "islower"}


def _unquote(raw: str) -> str:
    body = raw[1:-1]
    if "\\" not in body:
        return body
    try:
        return codecs.decode(body.encode("latin-1", "backslashreplace"), "unicode_escape")
    except (UnicodeDecodeError, UnicodeEncodeError, ValueError):
        return body


def tokenize(code: str) -> list[tuple]:
    out, pos = [], 0
    while pos < len(code):
        m = TOKEN.match(code, pos)
        if not m or m.end() == pos:
            if code[pos:].strip() == "":
                break
            pos += 1
            continue
        pos = m.end()
        kind = m.lastgroup
        raw = m.group(kind)
        out.append((kind, _unquote(raw) if kind == "str" else raw, raw))
    return out


def regions(template: str) -> list[str]:
    found = []
    for m in REGION.finditer(template):
        code = m.group(1) if m.group(1) is not None else m.group(2)
        if code is not None:
            found.append(code.strip("-+ \t\r\n"))
    return found


def _defined(token_lists) -> set[str]:
    names = set()
    for toks in token_lists:
        values = [v for _, v, _ in toks]
        if not values:
            continue
        if values[0] in ("set", "for", "macro", "call", "with"):
            for kind, v, _ in toks[1:]:
                if kind == "name" and v not in ("in", "recursive", "if", "else", "not", "and", "or"):
                    names.add(v)
                elif v in ("=", "in") and values[0] in ("set", "for", "with"):
                    break
    return names


def _fold(toks: list[tuple]) -> list[tuple]:
    """Fold constant string expressions until nothing changes."""
    toks = [t for t in toks]
    for _ in range(64):
        changed = False
        i = 0
        while i < len(toks):
            k = toks[i:i + 8]
            kinds = [t[0] for t in k]
            vals = [t[1] for t in k]
            new = None
            if kinds[:3] == ["str", "op", "num"] and vals[1] == "*" and float(vals[2]) <= 64:
                new, n = vals[0] * int(float(vals[2])), 3
            elif kinds[:3] == ["str", "op", "str"] and vals[1] in ("~", "+"):
                new, n = vals[0] + vals[2], 3
            elif kinds[:3] == ["op", "str", "op"] and vals[0] == "(" and vals[2] == ")" and \
                    not (i and toks[i - 1][0] == "name"):
                new, n = vals[1], 3
            elif kinds[:3] == ["str", "op", "name"] and vals[1] == "|" and vals[2] in ("reverse", "lower", "upper"):
                new, n = {"reverse": vals[0][::-1], "lower": vals[0].lower(), "upper": vals[0].upper()}[vals[2]], 3
            elif kinds[:8] == ["str", "op", "name", "op", "str", "op", "str", "op"] and vals[1] == "|" and \
                    vals[2] == "replace" and vals[3] == "(" and vals[5] == "," and vals[7] == ")":
                new, n = vals[0].replace(vals[4], vals[6]), 8
            elif kinds[:1] == ["op"] and vals[0] == "[":
                j, parts = i + 1, []
                while j + 1 < len(toks) and toks[j][0] == "str" and toks[j + 1][1] in (",", "]"):
                    parts.append(toks[j][1])
                    j += 2
                    if toks[j - 1][1] == "]":
                        break
                if parts and toks[j - 1][1] == "]" and j + 1 < len(toks) and toks[j][1] == "|" and toks[j + 1][1] == "join":
                    new, n = "".join(parts), j + 2 - i
            elif kinds[:4] == ["str", "op", "name", "op"] and vals[1] == "|" and vals[2] == "format" and vals[3] == "(":
                j, args = i + 4, []
                while j < len(toks) and toks[j][0] in ("str", "num"):
                    args.append(toks[j][1] if toks[j][0] == "str" else int(float(toks[j][1])))
                    j += 1
                    if j < len(toks) and toks[j][1] == ",":
                        j += 1
                if j < len(toks) and toks[j][1] == ")" and "%c" not in vals[0]:
                    try:
                        new, n = vals[0] % tuple(args), j + 1 - i
                    except (TypeError, ValueError):
                        new = None
            if new is not None and len(new) <= 4096:
                toks[i:i + n] = [("str", new, repr(new))]
                changed = True
            else:
                i += 1
        if not changed:
            break
    return toks


def risks(template: str) -> list[str]:
    if not isinstance(template, str):
        return []
    token_lists = [tokenize(code) for code in regions(template)]
    defined = _defined(token_lists)
    found = set()
    for toks in token_lists:
        if toks and toks[0][1] in ("import", "from", "include", "extends"):
            found.add("template import")
        for kind, value, raw in toks:
            if kind == "str":
                if DUNDER.search(value):
                    found.add("dunder name")
                if "%c" in value:
                    found.add("character formatting")
                if ESCAPED_UNDERSCORE.search(raw) or len(PRINTABLE_ESCAPE.findall(raw)) >= 4:
                    found.add("escaped characters")
                if value in INTROSPECTION:
                    found.add("object introspection")
        folded = _fold(toks)
        for i, (kind, value, raw) in enumerate(folded):
            prev = folded[i - 1] if i else ("", "", "")
            nxt = folded[i + 1] if i + 1 < len(folded) else ("", "", "")
            if kind == "str" and DUNDER.search(value):
                found.add("dunder name")
            if kind != "name":
                if kind == "str" and nxt[1] == "." and i + 2 < len(folded) and folded[i + 2][1] not in STRING_METHODS:
                    found.add("attribute access on a literal")
                if value in ("(", "[") and nxt[1] == {"(": ")", "[": "]"}[value] and prev[0] != "name" \
                        and prev[1] not in (")", "]") and i + 2 < len(folded) and folded[i + 2][1] in (".", "["):
                    found.add("attribute access on a literal")
                continue
            if DUNDER.fullmatch(value):
                found.add("dunder name")
            if value == "attr" and prev[1] == "|":
                found.add("attr filter")
            if value in defined:
                continue
            if value == "attr" and nxt[1] == "(":
                found.add("attr filter")
            if value in CODE_CALLS and nxt[1] == "(":
                found.add("process or code call")
            if value in INTROSPECTION and prev[1] == ".":
                found.add("object introspection")
            if value in JINJA_GLOBALS and nxt[1] in (".", "[", "|") and prev[1] != ".":
                found.add("Jinja global object access")
    return sorted(found)


def templates_in(value) -> list[str]:
    """chat_template may be a string or a list of {name, template} entries."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [x["template"] for x in value if isinstance(x, dict) and isinstance(x.get("template"), str)]
    return []


def assess(template: str, path: str, analysis: dict, issues: list) -> None:
    digest = hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    analysis.setdefault("chat_templates", []).append(digest)
    found = risks(template)
    if found:
        issues.append(Finding("TEMPLATE_INJECTION", "high", path,
                              "Chat template uses constructs associated with Jinja sandbox escapes",
                              ", ".join(found)))
