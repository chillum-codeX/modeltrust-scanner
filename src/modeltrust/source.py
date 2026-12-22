"""Bounded static triage for Python source. Never import or execute a candidate."""
import ast
import io
import tokenize
from collections import defaultdict

MAX_SOURCE = 256 * 1024
MAX_NODES = 50000
MAX_STATEMENT = 1024
CALLS = {
    "exec": "dynamic code", "eval": "dynamic code", "builtins.exec": "dynamic code",
    "builtins.eval": "dynamic code", "os.system": "process launch", "os.popen": "process launch",
    "subprocess.run": "process launch", "subprocess.Popen": "process launch",
    "subprocess.call": "process launch", "subprocess.check_call": "process launch",
    "subprocess.check_output": "process launch", "pickle.load": "deserialization",
    "pickle.loads": "deserialization", "torch.load": "deserialization",
    "joblib.load": "deserialization", "requests.get": "network request",
    "requests.post": "network request", "requests.request": "network request",
    "httpx.get": "network request", "httpx.post": "network request",
    "urllib.request.urlopen": "network request", "urllib.request.urlretrieve": "network request",
}


def parse_source(data):
    # Decode explicitly. A repository cannot select a Python codec through its header.
    source = data.decode("utf-8-sig")
    count = 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NEWLINE:
            count = 0
        count += 1
        if count > MAX_STATEMENT:
            raise ValueError("Statement exceeds token budget")
    tree = ast.parse(source)
    aliases = defaultdict(set)
    calls = []
    hits = set()
    for i, node in enumerate(ast.walk(tree)):
        if i >= MAX_NODES:
            raise ValueError("Node budget exceeded")
        if isinstance(node, ast.Import):
            for entry in node.names:
                if entry.asname:
                    aliases[entry.asname].add(entry.name)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module and len(node.module) <= 64:
            for entry in node.names:
                aliases[entry.asname or entry.name].add(node.module + "." + entry.name)
        elif isinstance(node, ast.Call):
            calls.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(node.value, ast.Constant) and node.value.value is True and any(
                (isinstance(t, ast.Name) and t.id == "trust_remote_code") or
                (isinstance(t, ast.Attribute) and t.attr == "trust_remote_code") for t in targets
            ):
                hits.add((node.lineno, "custom loader"))
    if any(len(values) > 16 for values in aliases.values()):
        raise ValueError("Import alias budget exceeded")
    return aliases, calls, hits


def review_python(data):
    """Return categories and line numbers only. Alias matches are conservative across scopes."""
    try:
        aliases, calls, hits = parse_source(data)
    except (SyntaxError, UnicodeError, RecursionError, ValueError, tokenize.TokenError, OverflowError):
        return None
    for call in calls:
        for kw in call.keywords:
            if kw.arg == "trust_remote_code" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                hits.add((call.lineno, "custom loader"))
        node, suffix = call.func, []
        while isinstance(node, ast.Attribute) and len(suffix) < 3:
            suffix.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            continue
        for root in aliases.get(node.id, set()) | {node.id}:
            if len(root) > 64:
                continue
            category = CALLS.get(".".join([root, *reversed(suffix)]))
            if category:
                hits.add((call.lineno, category))
    return sorted(hits)
