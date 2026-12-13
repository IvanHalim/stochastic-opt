# Local validation record

Runs on 5 December 2026 used macOS 13.4 arm64, CPython 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Test and notebook versions are recorded with the source hashes. [Test record](benchmarks/test_validation.json)

| Check | Observed outcome |
| --- | --- |
| Original checkout and installed 0.1.0 wheel | 61 tests passed in each environment |
| Revised checkout and installed 0.2.0 wheel | 84 tests passed in each environment, zero failures, errors or skips |
| Original curriculum | 24 real Jupyter kernel runs, covering the build-along twice and 22 lessons |
| Revised curriculum | 24 real Jupyter kernel runs, 172 executed code cells including the standalone repeat, 13 SVG outputs |
| Original and revised legacy benchmark | 60 completed backtests and nine operations cases in each run. Independent same-runtime finance and inventory reconstructions matched exactly |
| Revised replicated SAA studies | Fast and longer profiles both executed twice. The replication CSV and summary JSON matched byte-for-byte within each profile |
| Browser | Original and revised offline and loopback flows passed in local headless Chrome. Revised checks also displayed the positive-excess, zero-variance termination |
| Installation | Built the sdist, built a wheel from it, installed into a fresh venv, checked import origin and packaged HTML, ran the installed CLI and verified dependencies |
| Archive | Package builder verifies CRC and compares every archived member to its source bytes. The delivery was extracted for manifest, test and command checks |

## Baseline

`$ROOT` below is the revised checkout. `$PY` is its virtual-environment interpreter. The base interpreter was the available CPython 3.12.16 runtime. The following paths identify the isolated copies used during validation.

```bash
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
BASE=/private/tmp/stochopt-baseline
git archive --format=tar --output=/private/tmp/stochopt-b123bc7.tar HEAD
mkdir -p "$BASE"
tar -xf /private/tmp/stochopt-b123bc7.tar -C "$BASE"
cd "$BASE"
"$PY" -m pytest -q
"$PY" tools/run_benchmarks.py
env MPLCONFIGDIR=/private/tmp/stochopt-mpl IPYTHONDIR=/private/tmp/stochopt-ipython JUPYTER_RUNTIME_DIR=/private/tmp/stochopt-jupyter "$PY" tools/validate_notebooks.py
"$PY" tools/validate_browser.py --browser-config /private/tmp/stochopt-chrome.json
```

The archived revision was `b123bc7`. The first restricted test invocation produced 52 passes and nine socket-bind setup errors. Rerunning with loopback access produced 61 passes. The browser configuration selected the existing Google Chrome executable. The kernel and HTTP checks ran locally. The original manifest matched the initial working files. Comparing it with the raw Git blobs also exposed a line-ending dependency. The two CSV digests match after restoring CRLF, and all other blobs match directly. The revised Git attributes specify line endings for portable manifests.

The eight original CLI experiment/export command lines, their parameters and observed cases are retained in the baseline ledger. Each output bundle was parsed and checked for the expected applications, a populated CSV and embedded dashboard data. [Baseline CLI runs](benchmarks/baseline/cli.json) · [Independent comparison](benchmarks/baseline/validation.json)

## Revised source and installation

From the checkout, the final editable environment used the declared `learn,dev,browser` extras. The restricted initial dependency lookup could not resolve pytest. The install with package-index access succeeded. The final editable reinstall reused the local setuptools wheel and the already installed dependencies.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[learn,dev,browser]"
env PIP_NO_INDEX=1 PIP_FIND_LINKS=/private/tmp/llmt-core-wheels .venv/bin/python -m pip install -e ".[learn,dev,browser]"
.venv/bin/python -m pip check
.venv/bin/python tools/build_notebooks.py
env MPLCONFIGDIR=/private/tmp/stochopt-mpl IPYTHONDIR=/private/tmp/stochopt-ipython JUPYTER_RUNTIME_DIR=/private/tmp/stochopt-jupyter .venv/bin/python tools/validate_notebooks.py --write-outputs
.venv/bin/python -m pytest -q --junitxml=/private/tmp/stochopt-final-tests.xml
.venv/bin/python tools/run_benchmarks.py
.venv/bin/python tools/validate_browser.py --browser-config /private/tmp/stochopt-chrome.json
```

The unrestricted development install also supplied local wheel directories via `--find-links`. On another machine, the ordinary pip install above resolves the same declared dependency ranges. The notebook validator cleared code outputs and execution counts before each kernel run. It ran the build-along once from the project and once from a temporary directory with package imports blocked. The revision also passed the README's executable Python example, bytecode compilation, JupyterLab version check and `git diff --check`. [Notebook records](benchmarks/notebook_validation.json) · [Browser checks](benchmarks/browser_validation.json)

Wheel validation used a separate venv without system site-packages. Paths to the local wheel directories below are environment-specific. The ordinary networked equivalent builds with `python -m build` and installs the resulting wheel and pytest with pip.

```bash
env PIP_NO_INDEX=1 PIP_FIND_LINKS=/private/tmp/llmt-core-wheels "$PY" -m build --outdir /private/tmp/stochopt-build
python -m venv /private/tmp/stochopt-release-env
WHEELPY=/private/tmp/stochopt-release-env/bin/python
cd /private/tmp
"$WHEELPY" -m pip install --no-index --find-links /private/tmp/llmt-core-wheels --find-links /private/tmp/stochopt-test-wheels /private/tmp/stochopt-build/stochastic_opt-0.2.0-py3-none-any.whl pytest
"$WHEELPY" -m pip check
"$WHEELPY" -m pytest -q --import-mode=importlib "$ROOT/tests" --junitxml=/private/tmp/stochopt-wheel-tests.xml
/private/tmp/stochopt-release-env/bin/stochastic-opt demo --seed 7 --scenarios 70 --out /private/tmp/stochopt-wheel-demo
/private/tmp/stochopt-release-env/bin/stochastic-opt procurement --demand 40 80 140 --weights .25 .5 .25 --out /private/tmp/stochopt-wheel-procurement.json
```

Both wheel commands ran outside the project. The installed import was inside the new environment's `site-packages`. The source-parity test reads notebook/source fixtures from the checkout, while the numerical and application imports come from the wheel. The original wheel validation used the same build/install procedure separately under `/private/tmp/stochopt-baseline-build` and `/private/tmp/stochopt-baseline-wheel-env`, with pytest pointed at the archived baseline tests. [Package record](benchmarks/package_validation.json)

## Experiments and commands

Both profiles used `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1` and `OMP_NUM_THREADS=1` for the measured and repeat runs. The measurement wrapper invoked the module entry point in-process, measured elapsed time with `perf_counter` and read macOS peak RSS with `getrusage(RUSAGE_SELF)`. An earlier `/usr/bin/time -l` attempt wrote the study outputs but could not read a protected system counter. The recorded measurements below come from the successful runs.

```bash
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m stochastic_opt study --config configs/fast.json --out benchmarks/procurement/fast
python -m stochastic_opt study --config configs/long.json --out benchmarks/procurement/long
python -m stochastic_opt study --config configs/fast.json --out outputs/check-fast
python -m stochastic_opt study --config configs/long.json --out outputs/check-long
cmp benchmarks/procurement/fast/replications.csv outputs/check-fast/replications.csv
cmp benchmarks/procurement/fast/summary.json outputs/check-fast/summary.json
cmp benchmarks/procurement/long/replications.csv outputs/check-long/replications.csv
cmp benchmarks/procurement/long/summary.json outputs/check-long/summary.json
```

The revised CLI ledger includes the complete demo, bootstrap and GBM all-method runs, synthetic CSV import, all three original operations commands, dashboard re-export and the weighted procurement example. Two additional `serve --port 0` checks fetched both the health endpoint and HTML before terminating the server, once with generated data and once with `--results outputs/finance/results.json`. [CLI ledger](benchmarks/cli_validation.json) · [Study measurements and digests](benchmarks/study_validation.json) · [Legacy experiment reconstruction](benchmarks/reproducibility.json)

The external CI matrix for Linux, Windows and other Python versions remains unexecuted in this delivery. Browser checks used the installed local Chromium-family browser. CPU times, data hashes and floating-point solver paths can vary with library versions and architecture.

## Independent finite Sharpe comparison

This additional check solved 64 positive-mass, nonuniform, two-asset problems and compared each result with a fine independent grid. The largest grid advantage was 4.44e−16 in the recorded runtime.

```bash
python - <<'PY'
import numpy as np
from stochastic_opt.optimization import portfolio_solution

largest = 0.0
for seed in range(64):
    rng = np.random.default_rng(seed)
    returns = rng.uniform(-.06, .08, (7, 2))
    p = rng.dirichlet(np.ones(7))
    cap = .65
    first = np.linspace(1-cap, cap, 10001)
    payoffs = returns @ np.stack([first, 1-first])
    means = p @ payoffs
    ratios = (means-.005) / np.sqrt(p @ ((payoffs-means)**2))
    fit = portfolio_solution(returns, 'max_sharpe', weights=p, cap=cap, risk_free=.005)
    largest = max(largest, float(ratios.max()-fit['sharpe_ratio']))
print(largest)
assert largest < 1e-8
PY
```

## Verify the distributed ZIP

These checks were performed from an extracted copy. The ZIP has one top-level project directory, 88 manifest entries and the manifest itself. The notebook schema/execution scan found 23 distinct notebooks with sequential execution counts and zero stored errors. Local Markdown links resolved in the extracted tree.

```bash
cd "$ROOT"
python tools/package_project.py
python -m zipfile -e dist/stochastic-opt-lab.zip /private/tmp/stochopt-delivery
cd /private/tmp/stochopt-delivery/stochastic-opt
shasum -a 256 -c SHA256SUMS
"$WHEELPY" -m pytest -q --junitxml=/private/tmp/stochopt-zip-tests.xml
env OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 "$WHEELPY" -m stochastic_opt study --config configs/fast.json --out outputs/study-fast
cmp outputs/study-fast/summary.json benchmarks/procurement/fast/summary.json
cmp outputs/study-fast/replications.csv benchmarks/procurement/fast/replications.csv
"$WHEELPY" tools/run_benchmarks.py --out outputs/benchmark-repeat
cmp outputs/benchmark-repeat/benchmarks/reproducibility.json benchmarks/reproducibility.json
cmp outputs/benchmark-repeat/benchmarks/portfolio_pairs.csv benchmarks/portfolio_pairs.csv
"$WHEELPY" tools/package_project.py --out /private/tmp/stochopt-repacked.zip
cmp /private/tmp/stochopt-repacked.zip "$ROOT/dist/stochastic-opt-lab.zip"
```

The extracted suite passed all 84 tests. Both study files, both benchmark comparisons and the repacked archive matched. The packaging allowlist includes source, notebooks, tests, selected configuration and compact evidence. Local environments, repository metadata, caches and raw duplicate dashboard bundles fall outside that list.
