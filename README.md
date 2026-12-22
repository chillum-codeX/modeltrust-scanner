# ModelTrust Scanner

[![CI](https://github.com/chillum-codeX/modeltrust-scanner/actions/workflows/ci.yml/badge.svg)](https://github.com/chillum-codeX/modeltrust-scanner/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/LICENSE)

**Research preview · Python 3.10+**
Inspect model files before loading them. ModelTrust inventories files, verifies signed hashes, compares snapshots and spells out which checks could not run. The static scanner reads bytes and metadata without invoking a model loader.

Suppose a colleague sends you an updated adapter. A single weight has changed, and its new value looks ordinary. How would you know?

| Evidence supplied to the scanner | What the synthetic demo reports |
| --- | --- |
| Edited adapter alone | Passes the selected checks |
| Edited adapter and original snapshot | Requests review and identifies the changed tensor |
| Edited adapter and the signed inventory of the original | Blocks on a hash mismatch |

## Install the 0.11.0 release candidate

```sh
python -m pip install "modeltrust-scanner==0.11.0rc1"
modeltrust scan ./candidate --mode fast --out review
```

This preview adds an opt-in Safetensors policy, per-file ClamAV results, Python syntax checks and tighter shard validation. See the [release notes and measurements](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/docs/0.11.0rc1.md).

## Try it offline

Clone the preview into a trusted working directory and activate a fresh virtual environment. The core package has no required runtime dependencies.

```sh
git clone https://github.com/chillum-codeX/modeltrust-scanner.git
cd modeltrust-scanner
python -m pip install .
python examples/quickstart.py
```

The example creates two tiny files in a temporary directory. It prints `pass_in_scope` and then `review`. It downloads no models. To reproduce all three outcomes above, install the optional dependencies and run the full demo in a new output folder.

```sh
python -m pip install ".[all]"
python examples/prove.py --out proof-run
```

Open `proof-run/compared/report.html` and `proof-run/blocked/report.html`. The example verifies eight outcomes and uses an ephemeral signing key. For a real release, obtain the verification key independently from a trusted publisher.

## Inspect a local snapshot

```sh
modeltrust scan ./candidate --mode fast --out review
modeltrust scan ./candidate --reference ./approved --mode deep --out comparison
```

- **Fast** computes SHA-256 hashes and checks supported file structures and code patterns.
- **Standard** adds ClamAV and applicable ModelScan checks. These are separate programs. Missing required tools make a scan incomplete.
- **Deep** adds supported floating-point statistics, tensor fingerprints and LoRA update analysis. Install the `deep` extra or `all` first.

Use `--no-antivirus --no-modelscan` for a narrower offline comparison. Those switches omit coverage. The `all` extra installs Python libraries only. Run external tools in an isolated, unprivileged environment with trusted executables and current signatures.

Each output folder contains HTML, JSON, Markdown, SARIF and a file inventory. Add `--pdf review/summary.pdf` for a summary with the PDF extra installed. Keep reports outside the input. They can contain confidential paths, tensor names and findings.

| Exit | Decision | Meaning |
| --- | --- | --- |
| 0 | `pass_in_scope` | Required checks passed within the requested scope |
| 1 | `block` | A check failed or a high-severity issue was found |
| 2 | `invalid` | Input or command setup needs correction |
| 3 | `incomplete` | Required evidence is missing |
| 4 | `review` | Findings require human review |

A pass does not establish safety. Inspect the scope, missing checks and exact artifact digest before making a decision. A reference difference can be a legitimate update.

For restricted intake, use `--policy safetensors-only` with standard or deep mode. This requires a verified signed inventory and a passing ClamAV result for every file. It rejects repository code and recognized custom loader declarations. Missing evidence gives an incomplete result unless a more severe condition takes precedence. Files of 1 GiB or larger remain outside this integration's ClamAV coverage. See the [policy example](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/docs/usage.md#restricted-safetensors-intake).

## Experimental LoRA screening

The opt-in `--lora-family` check supports three narrow adapter layouts. On 360 held-out adapters it flagged 129 of 150 labeled positives and 36 of 210 benign controls. It missed 21 positives. All false alarms came from 60 harder controls. **Do not use this score for automatic approval.** See the [evaluation and coverage limits](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/docs/validation.md).

## Help improve coverage

Useful contributions include synthetic format fixtures, cross-platform tests and examples of false alarms that others can reproduce without downloading private weights. See [contributing](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/CONTRIBUTING.md), [security guidance](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/SECURITY.md) and the [command guide](https://github.com/chillum-codeX/modeltrust-scanner/blob/main/docs/usage.md).
