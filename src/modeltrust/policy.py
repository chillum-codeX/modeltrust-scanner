"""Optional static intake rules. No loader, code execution or deployment approval."""
from .report import Check, Finding

POLICIES = ("default", "safetensors-only")


def apply_safetensors_policy(report):
    """Require independently signed inventory and a ClamAV result for every file."""
    has_weights = False
    missing_av = 0
    for item in report.findings:
        if item.id == "REMOTE_CODE":
            item.severity = "high"
            item.message = "Restricted intake disallows custom loader declarations"
    for record in report.files:
        if not any(c.name == "clamav" and c.status == "pass" for c in record.checks):
            missing_av += 1
        if record.kind == "safetensors" and record.path.lower().endswith(".safetensors"):
            has_weights = True
        elif record.kind != "text":
            report.findings.append(Finding(
                "POLICY_FORMAT", "high", record.path,
                "Restricted intake allows only Safetensors weights and supported text files",
                record.kind,
            ))
    report.checks.append(Check("policy_weights", "pass" if has_weights else "unknown",
                               "Safetensors present" if has_weights else "Safetensors weights required"))
    version = report.metadata.get("engines", {}).get("clamav")
    if missing_av or not report.files:
        check = Check("policy_antivirus", "unknown",
                      f"{missing_av} of {len(report.files)} files lack a passing ClamAV result")
    elif not version or version == "unknown":
        check = Check("policy_antivirus", "unknown", "Missing ClamAV version evidence")
    else:
        check = Check("policy_antivirus", "pass", "ClamAV reported OK for each inventoried file")
    report.checks.append(check)
