# Security policy

Treat all model files as untrusted. Use immutable snapshots, separate trusted working directories, minimal privileges and restricted resource limits. External scanners run as local programs. The scanner does not configure a sandbox. Keep signing keys away from untrusted inputs, and keep private reports out of public issues.

This preview is intended for inspection and research. It cannot guarantee the absence of malicious behavior. The optional inference worker requires separate operator-managed isolation. The release does not provide a validated worker image.

For sensitive reports use GitHub's private vulnerability reporting option when available. If the repository does not offer that option, ask the maintainer for a private contact channel without sharing the issue details publicly. Include the affected version and a minimal safe reproduction. Do not send model weights or credentials.
