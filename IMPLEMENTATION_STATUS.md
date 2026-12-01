# Implementation status — v0.1.0

Implementation and local release checks are complete. This replaces the earlier recovery checkpoint; do not reconstruct the completed work.

## Completed

- Reusable stochastic modeling, scenario generation, risk measures, finite decisions, and portfolio optimization.
- Chronological backtesting with drift, self-financing fees, and explicit training-window records.
- Finance, inventory, project-duration, and server-capacity applications.
- CLI, bounded local server, responsive interactive dashboard, and offline HTML export.
- Main build-along notebook with inline implementation, explanations, experiments, charts, and package cross-checks.
- All 22 focused notebook lessons, with independently runnable experiments and exercises.
- 61 automated tests passed in both the development runtime and a fresh installed-wheel environment.
- Main notebook executed with and without the package; all focused lessons executed, using fresh IPython processes.
- 60 finance backtests and nine operations cases; independent same-runtime reproduction checks passed.
- Static/live browser interactions, mobile layout, exports, and error recovery passed.
- Setup guide, mathematical conventions, limitations, validation evidence, licensing, and CI configuration.

## Explicit validation boundary

The environment blocked Jupyter ZeroMQ kernel startup. Fresh IPython execution and notebook schema validation succeeded; actual Jupyter kernel transport is not claimed as tested. The default `tools/validate_notebooks.py` path still performs real fresh-kernel validation in a normal local or CI environment. The external Windows/Python CI matrix has not run here.

See `VALIDATION.md` and the machine-readable records in `benchmarks/` for exact results. The release archive includes source, tests, tools, notebooks with outputs, demo HTML, and benchmark evidence. Runtime environments and temporary outputs are excluded.
