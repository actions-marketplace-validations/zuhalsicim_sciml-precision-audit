# Contributing

Contributions that add deterministic invariant checks, attribution helpers, or reproducible model presets are welcome.

## Local Setup and Verification

Use Python 3.10 or newer:

```bash
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]" ruff vulture pylint
```

Run the full verification suite before opening a pull request:

```bash
python scripts/check_spdx.py
ruff check .
vulture
pylint --disable=all --enable=duplicate-code --fail-on=R0801 --min-similarity-lines=8 --ignore=tests src/sciml_precision_audit
pytest -v
python examples/01_quickstart.py
python examples/02_custom_array_audit.py
sciml-audit --demo
python -m build
```

## Engineering Standards

- Every `.py` file in `src/`, `tests/`, `examples/`, and `scripts/` must start with the 2-line Apache-2.0 SPDX header (`python scripts/check_spdx.py`).
- Keep `invariants.py`, `gate.py`, and `cli.py --audit-json` free of top-level `torch`, `numpy`, or `scipy` imports so the composite GitHub Action runs on bare Python runners.
- Mirror `src/sciml_precision_audit/` modules with focused test files under `tests/` and include deterministic assertions for both passing and failing inputs.
- Use LF (`\n`) line endings and plain technical prose without hype or unverified claims.
