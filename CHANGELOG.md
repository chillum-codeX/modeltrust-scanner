# Changelog

## Unreleased

### Detection

- **Symbolic pickle analysis** (`pickles.py`). Each opcode is simulated on a model stack and memo, so imports reached through `STACK_GLOBAL`, memo lookups, `INST`, `OBJ`, `NEWOBJ` and the extension registry are all resolved. Every import is classified against a short allowlist of PyTorch, NumPy and plain-Python globals. Calls on computed objects, imports whose names are built at load time, and state set directly on imported objects are reported.
- Pickles concatenated in one file, including the five-stream legacy `torch.save` layout, are analysed in full. Instructions a loader would run before a deliberately broken or truncated instruction are still reported.
- Bytes passed to `pickle.loads`-style callables, and bytes rebuilt through `_codecs.encode`, are analysed as embedded pickles.
- joblib files: inline NumPy arrays are skipped using joblib's own layout, object arrays are analysed as embedded pickles, and zlib, gzip, bz2 and xz compression is unpacked. Array and padding bytes are also read as instructions, because plain `pickle.load` would execute them.
- **ZIP archives are read through local headers with central-directory sizes**, as PyTorch's reader does. Members whose local and central names differ, and plaintext members marked encrypted, are reported. Pickle-looking members are analysed whatever their name. Deflate members and ZIP64 archives are supported.
- **NumPy**: NPY headers are parsed with `ast.literal_eval` and checked against the payload size, so clean arrays can pass. Object arrays are reported and their pickle payload is analysed, including inside NPZ archives.
- **Keras**: `.keras` configurations and legacy HDF5 `model_config` attributes are walked for `Lambda` layers, serialized bytecode, imports outside Keras, TensorFlow operation layers that reach files, and functions that disable safe mode.
- **Chat templates** in GGUF metadata, `tokenizer_config.json` and `.jinja` files are tokenized. Constant string expressions are folded so that names assembled from pieces are seen, and constructs associated with Jinja sandbox escapes are reported. Text outside `{{ }}` and `{% %}` is ignored.

### Policy changes

- A pickle that imports only allowlisted globals now produces a medium `UNSAFE_SERIALIZATION` finding (decision `review`) instead of always blocking. Dangerous imports, malformed streams, indirect calls and incomplete analysis still block.
- A pickle with no imports and no persistent references cannot call code; it produces an informational finding.
- `CHAT_TEMPLATE` is informational now that templates are analysed. `TEMPLATE_INJECTION` blocks.
- Pickles are analysed up to `ScanOptions.max_pickle_bytes` (256 MiB) instead of the 16 MiB text budget.
- SARIF reports informational and low findings as `note`.

### Evaluation

- `benchmarks/corpus.py` builds a labelled corpus of synthetic attacks and benign controls. Nothing in it is ever loaded.
- `benchmarks/compare.py` runs ModelTrust and other scanners over the corpus. See [docs/benchmark.md](docs/benchmark.md).
- CI runs the detection tests with h5py, scikit-learn and joblib installed, and tests on macOS.
