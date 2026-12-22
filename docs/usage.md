# Command guide

Use Python 3.10 or newer. From a clone, install with `python -m pip install ".[all]"` for the commands below. Work outside the inspected model and keep outputs separate from inputs.

## Verify a trusted release

In a trusted publishing environment, sign the inventory and JSON report using an Ed25519 PEM private key. A signature records the inspected bytes even when a scan reports a problem. Check the decision before sharing a manifest.

```sh
modeltrust scan ./approved --mode fast --out release --sign-key private.pem
modeltrust verify release/report.json release/report.json.sig public.pem
modeltrust scan ./candidate --mode fast --expected-manifest release/inventory.json --signature release/inventory.json.sig --public-key public.pem --out review
```

Obtain the public key through a trusted channel. Missing, changed or extra files block verification. If the publisher bound a revision using `--revision`, supply the same revision for the local comparison.

## Restricted Safetensors intake

Install the `sign` extra and a trusted ClamAV executable with current signatures. Use a read-only snapshot and an independently obtained verification key. Run external tools in an isolated environment.

```sh
modeltrust scan ./candidate --policy safetensors-only --expected-manifest trusted/inventory.json --signature trusted/inventory.json.sig --public-key trusted/publisher.pem --out review
```

The `scan` and `hf` commands accept this policy. It allows Safetensors weights and supported text. It requires at least one Safetensors file, a verified signed inventory, an available ClamAV version and an OK result for each file. A scanned folder with code, a recognized custom loader declaration or a disallowed format is blocked by policy. This alone does not establish malicious intent. Dependency manifests and chat templates can require review.

Using fast mode or disabling antivirus leaves required evidence missing. An incomplete scan returns exit 3 unless a block or invalid result takes precedence. Each report records the selected policy. The JSON field `summary.clamav_by_outcome` groups file counts and total file sizes by outcome. These sizes do not measure how many bytes ClamAV examined internally. This integration leaves files at or above 1 GiB unassessed by ClamAV even if hashing succeeds.

When ClamAV reports an outdated database, the scanner marks the affected results unknown. Update the signatures and rescan. An explicit detection still blocks intake.

Supply `--reference` only with a trusted baseline. It provides comparison data. The candidate still needs its own signature and antivirus results. The separate `--strict` option adds deep checks and requires a behavior run.

## Inspect a Hub revision

```sh
modeltrust preflight OWNER/MODEL --out metadata
modeltrust hf OWNER/MODEL --revision COMMIT --download-dir staged --max-download-gb 2 --mode fast --out inspected
```

Replace the capitalized values. Metadata alone normally yields exit 3. Read the revision in the metadata report and pin that exact commit. Use a new, empty staging directory. The size budget uses declared sizes in GiB, so enforce any hard storage limit separately. This command does not load the model for inference.

## Review a supported LoRA adapter

```sh
modeltrust scan ./adapter --mode deep --lora-family qwen2.5-3b --out review
```

Choose `gemma-2-2b`, `llama-3.2-3b` or `qwen2.5-3b` using trusted information about the base model. Matching requires one F32 Safetensors file with exactly the Q, K, V and O attention pairs at layer index 20, rank 16. See [evaluation limits](validation.md). A mismatched profile cannot produce a family score. Check `metadata.lora_family` in the JSON report.

## Automate review

Use a dedicated output directory for each run and check the process exit code before reading reports. An invalid command may exit before writing anything. In CI, inspect the requested mode, tool availability and required coverage before deciding how to handle an exit of zero. Strict mode additionally needs antivirus, a verified signed inventory, deep numerical checks and an isolated behavior run. Live inference remains unvalidated in this preview.
