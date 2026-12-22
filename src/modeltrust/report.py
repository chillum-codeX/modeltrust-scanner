"""Coverage is explicit. Only required checks control completeness."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

VERSION = "0.11.0rc1"
EXITS = {"pass_in_scope": 0, "block": 1, "invalid": 2, "incomplete": 3, "review": 4}


@dataclass
class Finding:
    id: str
    severity: str
    file: str
    message: str
    evidence: str = ""


@dataclass
class Check:
    name: str
    status: str
    detail: str
    required: bool = True


@dataclass
class FileRecord:
    path: str
    size: int
    kind: str
    sha256: str | None = None
    checks: list[Check] = field(default_factory=list)
    analysis: dict = field(default_factory=dict)


@dataclass
class Report:
    target: str
    revision: str | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    findings: list[Finding] = field(default_factory=list)
    files: list[FileRecord] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def all_checks(self):
        yield from self.checks
        for f in self.files:
            yield from f.checks

    @property
    def decision(self):
        if any(c.status == "fail" for c in self.all_checks()) or any(
                f.severity in {"high", "critical"} for f in self.findings):
            return "block"
        if any(c.status == "invalid" for c in self.all_checks()):
            return "invalid"
        if any(c.required and c.status != "pass" for c in self.all_checks()):
            return "incomplete"
        if not self.files:
            return "invalid"
        if any(f.severity != "info" for f in self.findings):
            return "review"
        if any(not f.sha256 or not f.checks for f in self.files):
            return "incomplete"
        return "pass_in_scope"

    def to_dict(self):
        checks = list(self.all_checks())
        # File sizes grouped by engine outcome, not a claim about bytes read by the engine.
        antivirus = {key: dict(files=0, bytes=0) for key in ("pass", "fail", "unknown", "skipped")}
        for f in self.files:
            status = next((c.status for c in f.checks if c.name == "clamav"), "skipped")
            bucket = antivirus.get(status, antivirus["unknown"])
            bucket["files"] += 1
            bucket["bytes"] += f.size
        return dict(asdict(self), schema="modeltrust/2", version=VERSION,
                    decision=self.decision, exit_code=EXITS[self.decision],
                    summary=dict(files=len(self.files), bytes=sum(f.size for f in self.files),
                                 clamav_by_outcome=antivirus,
                                 hashed_bytes=sum(f.size for f in self.files if f.sha256),
                                 required_checks=sum(c.required for c in checks),
                                 required_passed=sum(c.required and c.status=="pass" for c in checks),
                                 unknown_checks=sum(c.status in {"skipped","unknown"} for c in checks),
                                 findings={s:sum(f.severity==s for f in self.findings)
                                     for s in ("critical","high","medium","low","info")}))

    def markdown(self):
        from .render import markdown
        return markdown(self)
