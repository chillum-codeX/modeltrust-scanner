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

## Read pickle and archive findings

Pickle-derived files can run code when loaded. ModelTrust simulates their instructions without importing anything and reports what a loader would do.

| Finding | Severity | Meaning |
| --- | --- | --- |
| `DANGEROUS_PICKLE_GLOBAL` | critical | An import can run commands, load code or reach files or the network |
| `DYNAMIC_PICKLE_IMPORT` | critical | An import name is computed while loading |
| `INDIRECT_PICKLE_CALL` | high | A call targets an object the pickle computed, such as the result of `getattr` |
| `PICKLE_EXTENSION_CODE` | high | An import goes through the `copyreg` extension registry |
| `PICKLE_STATE_ON_GLOBAL` | high | State is written directly onto an imported object |
| `MALFORMED_PICKLE` | high or medium | The stream breaks after instructions a loader would already have run |
| `MULTIPLE_PICKLES`, `TRAILING_DATA` | medium | More data follows the first pickle; every pickle stream was analysed |
| `UNRECOGNIZED_PICKLE_GLOBAL` | medium | An import is outside the reviewed allowlist, for example a scikit-learn class |
| `UNSAFE_SERIALIZATION` | high, medium or info | Summary for the file: high with any indicator above, medium for allowlisted imports, info when there are no imports at all |
| `ZIP_HEADER_MISMATCH`, `ZIP_FLAG_ANOMALY` | high | ZIP metadata that lets parsers disagree about what an archive contains |
| `NUMPY_OBJECT_PICKLE` | high | An NPY array, or an array inside NPZ, stores a pickle |
| `KERAS_LAMBDA_LAYER`, `KERAS_SERIALIZED_CODE`, `KERAS_TF_OP` | high | Keras configuration carries code or reaches files |
| `KERAS_ARBITRARY_IMPORT`, `KERAS_UNSAFE_FUNCTION` | critical | Keras configuration imports a dangerous callable or disables safe mode |
| `TEMPLATE_INJECTION` | high | A chat template uses constructs associated with Jinja sandbox escapes |

A `review` decision for a PyTorch checkpoint usually means its pickle imports only allowlisted rebuild functions. Load it with `torch.load(..., weights_only=True)` or convert it to Safetensors. HDF5 files are scanned as bytes for Keras configurations; the HDF5 structure itself is not parsed, so those scans report `incomplete`.
