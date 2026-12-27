# Contributing to AegisAI

1. Fork the repository and create a feature branch.
2. Install the development dependencies: `pip install -e ".[dev]"`
3. Make the change and add a test that fails without it.
4. Run `ruff check aegis tests scripts hf_space` and `pytest`.
5. Open a pull request describing what changed and why.

Please open an issue before starting a large architectural change.

Two rules specific to this project:

- Never report a metric that was not measured. If a value is unavailable,
  raise an error or return `None` instead of a placeholder.
- Loading a model artifact can execute code. Do not add a way to load one
  from a location that a request can choose.
