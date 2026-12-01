# Validation record — stochastic-opt 0.1.0

Validated on 1 December 2026. This document records executed checks, not planned checks.

## Results

| Check | Actual result | Evidence |
| --- | --- | --- |
| Automated tests in the development runtime | 61 passed; 0 failures, errors, or skips | `benchmarks/test_validation.json` |
| Built-wheel tests in a fresh virtual environment | 61 passed; 0 failures, errors, or skips | `benchmarks/package_validation.json` |
| Dependency resolution | Fresh wheel installation succeeded; `pip check` found no broken requirements | `benchmarks/package_validation.json` |
| Installed CLI and packaged HTML | Four-case demo generated outside the source directory; HTML template present in installed wheel | `benchmarks/package_validation.json` |
| Main notebook, package available | All 34 code cells passed; three SVG charts produced | `benchmarks/notebook_validation.json` |
| Main notebook, package import blocked | All 34 code cells passed in a separate working directory | `benchmarks/notebook_validation.json` |
| Focused curriculum | All 22 notebooks passed, three code cells each | `benchmarks/notebook_validation.json` |
| Notebook format and outputs | Valid nbformat v4; execution counts and outputs saved | Notebooks and execution record |
| Finance benchmark | 60 completed backtests: ten methods × three seeds × two scenario models; zero infeasible cases in this particular sample | `benchmarks/reproducibility.json` |
| Operations benchmark | Nine experiments: inventory, scheduling, and capacity for each of three seeds | `benchmarks/experiments/results.json` |
| Independent reproduction | Reconstructed finance and inventory cases matched their complete JSON exactly in the same runtime | `benchmarks/reproducibility.json` |
| Browser checks | Static and live app flows passed; zero JavaScript errors and zero external network requests | `benchmarks/browser_validation.json` |

## Notebook execution limitation

Fresh Jupyter kernel execution was attempted through `nbclient`, but this environment rejected ZeroMQ socket operations: `Operation not permitted (src/ip_resolver.cpp:542)`, followed by kernel termination before `kernel_info` was returned.

The successful notebook checks used **fresh IPython processes**, one per notebook execution, running every code cell sequentially and recording rich outputs. The main notebook was also executed with `stochastic_opt` imports explicitly blocked to verify that its inline implementation is sufficient. The 24 successful execution records consist of the main notebook twice plus 22 focused lessons: 134 code-cell executions, representing 100 distinct code cells.

This validates the code and notebook data format, but **does not establish that Jupyter's kernel transport or the JupyterLab UI worked in this environment**. The normal validator remains included and defaults to fresh Jupyter kernels:

```bash
python tools/validate_notebooks.py --write-outputs
```

The explicitly selected alternative used here was:

```bash
python tools/validate_notebooks.py --engine ipython --write-outputs
```

## Mathematical and application checks

The tests include independently calculated answers and behavioral invariants:

- Weighted and tied discrete CVaR, fractional tail mass, translation, negative loss, and stable exponential utility.
- Analytic two-asset minimum-variance and CVaR allocations, risk-parity contributions, constraint feasibility, undefined zero-variance objectives, and explicit solver failure handling.
- Brownian and GBM moments, exact OU limits, deterministic process limits, covariance validation, and singular covariance support.
- Multivariate whole-row bootstrap behavior and multiplicative compounding of constant returns.
- Cash-entry fees, complete-switch fees, the self-financing identity, and drifting buy-and-hold weights between rebalances.
- Future-data perturbations under both bootstrap and GBM scenario models, preserving earlier allocations, training hashes, and realized results.
- Strict chronological CSV and backtest dates; rejection of missing, nonfinite, and malformed data.
- Newsvendor economics, parallel project paths and graph cycles, and server overflow costs.
- Actual local API computation, input rejection, origin checks, missing routes, CLI output, and safe JSON/HTML boundaries.
- Hash checks that the inline master notebook matches the package source used to generate it.

Tests use numerical tolerances where appropriate. Statistical moment tests are seeded sanity checks; they do not prove a model describes real data.

## Browser validation

A real headless Chromium browser exercised both the saved HTML viewer and the local HTTP application. Checks covered all four cases, strategy selection, outcome/risk tabs, allocation and decision logs, JSON download, a newly computed experiment, invalid-input recovery, and mobile layout at 390 pixels. Desktop and mobile screenshots were also inspected. Source labels containing script-like text were rendered as text without execution.

The browser used an environment-supplied Chromium executable and launch configuration. Users can reproduce with standard Playwright Chromium:

```bash
python -m pip install -e ".[browser]"
python -m playwright install chromium
python tools/validate_browser.py
```

## Environments

| Environment | Python | NumPy | SciPy | Use |
| --- | --- | --- | --- | --- |
| Development runtime, Linux | 3.12.14 | 2.3.5 | 1.17.0 | Tests, benchmarks, notebook code execution, browser checks |
| Fresh virtual environment, Linux | 3.12.14 | 2.5.5 | 1.18.1 | Built-wheel installation, all 61 tests, installed CLI demo |

Both test runs used pytest 9.2.0. The fresh environment was created without access to system site-packages. The wheel and its declared development dependencies were installed through pip. Tests ran outside the checkout using `--import-mode=importlib`; the imported package path was checked to be inside the virtual environment. The wheel includes the HTML template and entry point.

Dependency ranges are declared in `pyproject.toml`. These two observed combinations are not a claim that every combination in those ranges was tested. Windows and Python 3.10 checks are configured in `.github/workflows/ci.yml`, along with standard Jupyter execution, but external CI was not run during this delivery.

## Reproducing the experiments

```bash
python -m pip install -e ".[learn,dev]"
python -m pytest -q
python tools/validate_notebooks.py --write-outputs
python tools/run_benchmarks.py
```

The benchmark script uses seeds 7, 11, and 19. Finance uses 252 synthetic observations, an 84-observation rolling window, a 21-observation rebalance interval, 150 scenarios per fit, and both bootstrap and GBM models. Operations use 300 training and 2,000 independent test scenarios per case. The finance and inventory reconstruction assertions compare settings, decisions, outcomes, and hashes rather than only a rounded performance statistic.

Canonical SHA-256 for the independently reproduced seed-7 bootstrap finance case:

`9e70731dd78289fc7d8aba2d2900ba30fc1d627b06e8e02cbf6a4ef11ef45960`

This digest is specific to the recorded numerical runtime. New dependency versions can produce small solver differences; compare numerical results with appropriate tolerances rather than demanding cross-version byte equality. The benchmark itself checks same-runtime repeatability on each run.

## Boundaries of the evidence

The default experiments use synthetic data and a static asset universe. They establish software behavior under explicit assumptions, not investment performance, production readiness, or population chance feasibility. Numerical convergence is not a global optimality certificate for Sharpe optimization or risk parity. Scenario minimax only covers the supplied scenarios. The chance portfolio is a finite-grid optimum. Operations intervals condition on the simulation model.

The implementation includes the requested application, notebook curriculum, tests, exports, and reproducibility tools. The remaining environmental validation boundary is a real Jupyter kernel run and the external operating-system/Python CI matrix; neither is represented as already passed.
