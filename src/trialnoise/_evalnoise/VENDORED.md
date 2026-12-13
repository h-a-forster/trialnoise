# Absorbed evalnoise core

`components.py`, `data.py`, `power.py`, `reml.py` and `simulate.py` (along with
`trialnoise/adapters.py`) were absorbed from [evalnoise](https://github.com/h-a-forster/evalnoise)
at commit `9235215` and are now owned and maintained directly in `trialnoise`.

They are re-exported as part of `trialnoise`'s public Python API (see `trialnoise/__init__.py`)
and exposed on the CLI via `trialnoise eval`. Their unit tests live in `tests/test_evalnoise_*.py`
and `tests/test_adapters.py`. `trialnoise/decompose.py` builds the Terminal-Bench-specific
extensions (the cell component, strata, nested terms) on top of these estimators.
