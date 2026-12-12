# Contributing

Please open an issue with your OS, Python and scanner versions, scan mode, expected decision and observed decision. Use small synthetic inputs. Remove private paths, credentials and identifying metadata. For a security issue follow [SECURITY.md](SECURITY.md).

To check a change, use a fresh virtual environment from the repository root.

```sh
python -m pip install ".[all]"
python -m unittest discover -s tests -v
python examples/prove.py --out proof-run
```

Choose a new demo folder for each run. Add a regression test with your fix. A missing required check should remain visible in the report and should prevent a pass.
