# Contributing to CiteWise

Thank you for contributing to CiteWise! Please review [docs/SPEC.md](docs/SPEC.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before opening a pull request.

## Local Setup

1. Create a virtual environment with Python 3.11+ and install dev + eval extras:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev,eval]"
   pre-commit install
   ```

2. Copy `.env.example` to `.env` if you plan to run live provider queries (all unit/integration tests and dry-run evals run completely offline without API keys).

## Ground Rules

- Keep **all prompts** in `src/citewise/graph/prompts.py` and **all settings** in `src/citewise/config.py`.
- Never commit `.env`, API keys, uploaded files, or local database/vector artifacts.
- Wrap all untrusted document, web, and tabular text with `sanitize_untrusted_text()` and the standard delimiter tags.
- Use full type annotations (`mypy --strict`) and Pydantic schemas at module boundaries.
- Never log raw user queries or secrets; use `query_fingerprint()` and `redact_secrets()` from `citewise.logging_setup`.
- Every new feature or bug fix requires focused `pytest` tests that run offline.

## Checks to Run Before Opening a PR

These match `.github/workflows/ci.yml`:

```bash
ruff check src/ app/ tests/ scripts/
ruff format --check src/ app/ tests/
mypy src/citewise/
mypy app/
pytest tests/ -q
python -m citewise.evaluation.run_eval --target compare --dry-run --embeddings fake --no-ragas --output-dir /tmp/citewise-eval-smoke
```

## Pull Request Process

1. Fork or branch from `main` with a clear descriptive name (e.g., `feat/ocr-loader` or `fix/sql-timeout`).
2. Keep PRs focused and small; document any new environment variables in both `.env.example` and `README.md`.
3. Update `docs/SECURITY.md` if your change affects prompt handling, SQL validation, upload parsing, authentication, or logging.
4. Confirm all checks above pass locally and explain your verification steps in the PR description.
