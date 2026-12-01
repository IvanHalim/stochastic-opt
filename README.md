# stochastic-opt

**Model uncertainty, simulate outcomes, measure risk, choose decisions, and test them on unseen outcomes.**

A Python learning project for stochastic optimization, with finance as the main case study and a reusable decision engine for inventory, project duration, and server capacity. It includes a local interactive application, an offline results viewer, and a notebook that builds the implementation step by step.

The default data is explicitly **synthetic**. The finance case also accepts a CSV of historical daily simple returns. No credentials, paid services, downloaded market data, or external browser assets are needed to run the examples.

## Start here

1. Open `Stochastic_Opt_Demo.html` in a browser to explore saved results immediately.
2. Read and run `Build_Stochastic_Opt_Step_by_Step.ipynb`. It contains explanations, actual implementation code, experiments, checks, charts, and the application template inline. It works without importing this package.
3. Use the [22 focused lessons](notebooks/README.md) to investigate each topic independently. These lessons import the package.
4. Modify a model or objective, reproduce the experiments, and compare on held-out outcomes.

## Install and run

Use Python 3.10 or newer. From the extracted `stochastic-opt` directory:

```bash
python -m venv .venv
```

Activate the environment on macOS/Linux:

```bash
source .venv/bin/activate
```

Or in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If activation is restricted, use `.venv\Scripts\python.exe` in place of `python` in the commands below. On macOS/Linux, the equivalent is `.venv/bin/python`.

```bash
python -m pip install -e ".[learn,dev]"
python -m stochastic_opt serve
```

Open <http://127.0.0.1:8768>. The server initially generates four small examples and then prints the address. Stop it with Ctrl+C. It binds only to the local machine and is intended for local learning, not public deployment. Use `--port 8769` if the default port is occupied.

To open the notebooks:

```bash
python -m jupyterlab
```

Select the main notebook and **Restart Kernel and Run All**. Its local server is off by default, so execution does not block. Outputs are saved in a new `notebook_output/stochastic_opt/run_*` directory on every run.

For just the standalone main notebook, install `numpy scipy matplotlib jupyterlab nbformat`; no project checkout is required. For only the CLI and local app, `python -m pip install -e .` installs the two runtime dependencies: NumPy and SciPy.

## What is implemented

| Area | Implementations |
| --- | --- |
| Stochastic modeling | Normal, lognormal, Poisson and Student-t sampling; Brownian motion; correlated GBM; exact Ornstein–Uhlenbeck transitions; scalar Euler–Maruyama |
| Simulation | Seeded Monte Carlo; mean confidence intervals; correlated return scenarios; whole-row moving-block bootstrap; paired comparisons |
| Risk analysis | Weighted mean and variance; discrete VaR and CVaR; loss exceedance probabilities; exponential loss certainty-equivalent; drawdown; hypothetical stress shocks |
| Decision theory | Expected loss, CVaR, mean–CVaR, scenario minimax, minimax regret, utility and empirical chance constraints |
| Optimization | Finite-action search; CVaR and scenario minimax linear programs; numerical portfolio optimization; finite-grid chance-constrained portfolios |
| Validation | Independent simulation holdouts; chronological walk-forward backtests; self-financing transaction costs; future-data perturbation checks; multi-seed/model comparisons |

| Case study | Decision | Uncertainty | Evaluation |
| --- | --- | --- | --- |
| Finance | Long-only, fully invested portfolio weights | Bootstrapped or calibrated GBM returns | Past-only rolling fits, realized net wealth, drawdown, daily tail loss, trading fees |
| Inventory | Order quantity before demand is observed | Lognormal demand | Profit/cost, tail loss, stockout probability and interval |
| Project scheduling | Which tasks to accelerate | Lognormal durations on a dependency DAG | Upfront and lateness cost, completion after deadline |
| Server capacity | Number of servers for a planning interval | Bursty load | Capacity and overflow cost, overload probability and interval |

Operations examples select actions using training scenarios and evaluate on an independent test sample. All policies share the same test sample for fair paired comparisons. The chance policy limits the relevant training event rate to 10% while minimizing expected cost. Held-out Wilson intervals show sampling uncertainty; they are not a guarantee under a different demand model.

## Portfolio methods and what their answers mean

All portfolio weights are nonnegative, sum to one, and obey the supplied weight cap. Scenario returns and parameters such as the return target, loss threshold, and risk-free return must use the **same horizon**.

| Method | Objective | Scope of solution |
| --- | --- | --- |
| `equal_weight` | Equal allocation | Baseline; constraints are still checked |
| `min_variance` | Minimum scenario variance | Numerical convex optimization |
| `mean_variance` | Risk aversion × variance − expected return | Numerical convex optimization |
| `max_sharpe` | Maximum scenario excess return / standard deviation | Multiple numerical starts; no global optimality claim |
| `expected_utility` | Maximum expected log wealth | Numerical convex optimization; fixed log utility |
| `min_cvar` | Minimum CVaR loss | Finite-scenario linear program |
| `mean_cvar` | Mean loss + risk aversion × CVaR loss | Finite-scenario linear program |
| `robust` | Minimum worst supplied scenario loss | Finite-scenario linear program |
| `chance` | Minimum mean loss, subject to an empirical loss-probability limit | Best feasible point on an explicit simplex grid |
| `risk_parity` | Equal normalized contributions to variance | Multiple numerical starts; inspect the reported residual |

Use `portfolio_solution` to set caps, minimum expected return, CVaR ceilings, risk preference, or the chance-grid resolution. CVaR ceilings are supported by the two CVaR methods. Expected log utility and risk parity do not use the `risk_aversion` argument. Numerical objectives may be rescaled internally; use the reported risk and return metrics to compare methods. Solver status and optimality scope are exported with each decision.

Infeasible or undefined strategies are reported explicitly. There is no silent equal-weight fallback. Risk parity requires positive individual scenario variances; undefined zero-variance Sharpe/risk ratios are rejected. Equal risk contributions can be unattainable under caps or other constraints, so convergence alone does not imply a zero parity residual.

## Reuse the generic decision engine

Each row is a candidate action; each column is the loss under the same scenario. Larger loss means worse, and negative loss means a gain.

```python
import numpy as np
from stochastic_opt.optimization import select_decision
from stochastic_opt.evaluation import evaluate_decision

training_losses = np.array([[0, 0, 12], [4, 4, 4]])
choice = select_decision(training_losses, criterion="cvar", alpha=0.8)
assert choice["index"] == 1

# Generate these independently of the training sample in a real experiment.
held_out_losses = np.array([[0, 9, 0, 15], [4, 4, 4, 4]])
evaluation = evaluate_decision(held_out_losses[choice["index"]], threshold=5)
print(evaluation)
```

To add another domain, implement the function that maps candidate actions and uncertain scenarios to a loss matrix. Use independent evaluation scenarios and state what event a chance constraint actually limits.

## CLI examples

```bash
python -m stochastic_opt demo --seed 7 --scenarios 300 --out outputs/demo
python -m stochastic_opt finance --methods all --model bootstrap --seed 7 --out outputs/finance
python -m stochastic_opt finance --methods all --model gbm --cost-bps 10 --out outputs/gbm
python -m stochastic_opt operations inventory --train 300 --test 2000 --out outputs/inventory
python -m stochastic_opt operations scheduling --out outputs/scheduling
python -m stochastic_opt operations capacity --out outputs/capacity
python -m stochastic_opt serve --results outputs/finance/results.json
python -m stochastic_opt report outputs/finance/results.json --out outputs/finance.html
```

Experiments export `results.json`, `summary.csv`, and a self-contained `dashboard.html`. The dashboard supports case and strategy selection, comparison tables, charts, allocation details, hypothetical shocks, decision logs, and JSON download. The offline version explores existing results. The local app also computes new synthetic examples. New browser experiments are retained in the page until reload; download JSON to retain them.

The default local finance experiment uses four representative methods to keep iteration fast. Use `finance --methods all`, then `serve --results ...`, to inspect all ten. The included `Stochastic_Opt_Demo.html` already contains all ten methods and the three operations cases.

### Historical returns

Provide daily **simple returns**, not prices, log returns, or percentages expressed as whole numbers:

```csv
date,asset_a,asset_b
2024-01-02,0.010,-0.002
2024-01-03,-0.005,0.003
2024-01-04,0.001,0.000
```

The full file needs more observations than the lookback. Headers must be unique, dates must be strictly increasing `YYYY-MM-DD`, every value must be finite, and returns must exceed −1. Missing data is rejected. The included CSV is synthetic and is only a format example:

```bash
python -m stochastic_opt finance --csv examples/synthetic_returns.csv --lookback 84 --methods all --out outputs/csv_example
```

For historical analysis, replace the CSV with your prepared data and record its provenance. The system does not reconstruct delisted assets, corporate actions, exchange calendars, or point-in-time universe membership. Annualized metrics use 252 observations per year; irregularly sampled rows do not automatically become trading days.

## Mathematical and accounting contracts

- **CVaR:** the tail contains exactly `1 - alpha` probability mass, including fractional mass at a discrete quantile boundary. The LP quantile variable is unrestricted, including negative values. Zero-probability scenarios do not affect scenario minimax or regret.
- **Processes:** GBM and OU use exact model transitions at the observation grid. Euler–Maruyama is an approximation. Covariance validation permits positive semidefinite, including singular, matrices.
- **Bootstrap:** assets are sampled together in contiguous, noncircular blocks. Simple returns compound multiplicatively. Block boundaries and finite history limit the temporal dependence preserved.
- **Backtests:** at index `t`, calibration uses only `[t-lookback:t]`. Trading occurs before return `t`. Portfolio weights drift between rebalances. The scenario horizon stays equal to the rebalance frequency even when the final test segment is shorter.
- **Fees:** with pre-trade asset weights `a`, target weights `w`, fee rate `c`, and post-fee wealth fraction `v`, solve `v + c * sum(abs(v*w - a)) = 1`. The initial purchase is charged. A full switch charges sale and purchase. Reported total fees are measured relative to initial wealth.
- **Metrics:** equity includes pre-trade initial wealth. Volatility uses the sample standard deviation; zero-volatility Sharpe is undefined and reported as null. Daily historical CVaR is descriptive and differs from the optimization horizon's scenario CVaR.
- **Evaluation:** Monte Carlo intervals assume independent scenarios. They do not measure model uncertainty. Stress shocks have no probabilities assigned and are evaluated on the initial training-window allocation.

## Validation and reproduction

The delivered release passed **61 automated tests**, 60 synthetic portfolio backtests across three seeds and two scenario models, nine operations experiments, and static/live browser checks. The main notebook passed both with the package present and with its import blocked; all 22 focused lessons also passed.

**Notebook execution caveat:** this build environment blocked Jupyter's ZeroMQ kernel startup. Every code cell was instead executed in fresh IPython processes, with saved outputs and notebook schema validation. Actual Jupyter transport was not validated here. The standard fresh-kernel validator is included and is the default command below. See [VALIDATION.md](VALIDATION.md) for actual evidence and boundaries.

```bash
python -m pytest -q
python tools/validate_notebooks.py --write-outputs
python tools/run_benchmarks.py
```

The explicit alternative for an environment that cannot start kernels is:

```bash
python tools/validate_notebooks.py --engine ipython --write-outputs
```

Browser validation is optional:

```bash
python -m pip install -e ".[browser]"
python -m playwright install chromium
python tools/validate_browser.py
```

When package source changes, regenerate notebooks with `python tools/build_notebooks.py` and execute them again. A source-hash test detects stale inline implementations. The generator is the source of notebook text and experiments; edit it to make durable curriculum changes. Regeneration clears saved execution outputs.

`benchmarks/experiments/results.json` preserves all experiments, settings, solver outcomes, and training hashes; `summary.csv` contains comparable metrics. The benchmark script independently reconstructs a finance case and an inventory case and asserts exact JSON equality in the same environment. Cross-version floating-point/solver equality is not promised. Recorded validation is from Linux and Python 3.12; the included CI configuration additionally targets Windows and Python 3.10, but those CI runs have not been performed as part of this delivery.

## Project layout

| Path | Purpose |
| --- | --- |
| `stochastic_opt/` | Modeling, simulation, risk, decisions, evaluation, and backtesting |
| `stochastic_opt/applications/` | Finance and operations case studies |
| `stochastic_opt/web/index.html` | Shared local/offline dashboard template |
| `Build_Stochastic_Opt_Step_by_Step.ipynb` | Standalone build-along, with 34 code cells |
| `notebooks/` | 22 focused experiments, explanations, checks, and exercises |
| `tests/` | Mathematical, chronological, application, report, and API checks |
| `tools/` | Notebook generation/execution, benchmarks, and browser validation |
| `benchmarks/` | Actual execution and reproducibility evidence |
| `examples/synthetic_returns.csv` | Explicitly synthetic sample input |

## Scope and extensions

This version implements finite-scenario single-stage decisions and rolling reoptimization. It does not implement general multistage recourse trees, distributionally robust ambiguity sets, reinforcement learning, continuous-time trading, derivative pricing, or a proof of population chance feasibility. The scheduling example has precedence constraints but no shared-resource constraints; the capacity example is not a queueing latency model. Finance excludes taxes, slippage, market impact, shorting, leverage, and transaction-cost-aware allocation objectives.

Useful extensions include correlated operational shocks, nested validation for model selection, importance sampling, queueing simulation, resource-constrained scheduling, and explicit two-stage recourse. Keep those separate from claims already supported by this release.

## References

- Rockafellar and Uryasev, *Optimization of Conditional Value-at-Risk*, Journal of Risk 2(3), 2000: [DOI](https://doi.org/10.21314/JOR.2000.038); [author publications](https://uryasev.github.io/publications/).
- [SciPy HiGHS linear programming documentation](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html).
- [NumPy random Generator documentation](https://numpy.org/doc/stable/reference/random/generator.html).

MIT licensed. The code is an educational implementation; synthetic comparisons demonstrate behavior under assumptions, not verified investment performance.
