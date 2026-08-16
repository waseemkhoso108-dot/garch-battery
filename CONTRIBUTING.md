# Contributing

## Setup

```bash
git clone https://github.com/waseemkhoso108-dot/garch-battery.git
cd garch-battery
pip install -e ".[dev]"
pre-commit install  # optional but recommended: runs ruff on every commit
```

## Before opening a PR

```bash
ruff check src/ tests/ examples/
ruff format src/ tests/ examples/
pytest -v
```

CI runs the same three steps (lint, format check, tests on Python 3.10-3.12) on every push and PR.

## Adding a new specification to the battery

Specifications live in `src/garch_battery/specifications.py` as declarative `(vol_structure, distribution)` entries -- adding one to `_VOL_STRUCTURES` or `_DISTRIBUTIONS` automatically expands the battery (and its test coverage, since the test suite iterates `default_specifications()`) without touching any fitting/ranking/MCS/backtest code.

## Adding a new loss function / test statistic

`forecasting.py`'s `qlike_loss` and `mcs.py`'s `Tmax`/`TR` statistics follow the same pattern: a pure function operating on a loss matrix, with no knowledge of GARCH specifically. A new loss function or MCS statistic should be addable the same way -- see `mcs.py`'s `_tr_statistic` for the shape a second statistic implementation takes.

## Reporting a bug

Open an issue with: the specification/data that triggered it, the full traceback, and `garch_battery.__version__`. A minimal reproducible example (a short synthetic series, not your actual proprietary data) is the single most useful thing you can include.
