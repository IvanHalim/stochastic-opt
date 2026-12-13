# Stochastic optimization laboratory

Choose a decision before an uncertain outcome, price what happens afterwards, and test the decision on new outcomes. This Python lab uses the same weighted loss functions and continuous solver for two-stage procurement and portfolio allocation. Inventory, project scheduling and server capacity show when finite actions are a natural model.

## Run a worked problem

Use Python 3.10 or newer. The runtime dependencies are NumPy and SciPy. The learning and development extras add Jupyter, Matplotlib and the test tools.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn,dev]"
python -m stochastic_opt procurement --demand 40 80 140 --weights .25 .50 .25 --out outputs/procurement.json
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell, or run `.venv\Scripts\python.exe` directly. For the CLI alone, install with `python -m pip install -e .`.

In this example regular supply costs 3 per unit and the advance order is capped at 140. After observing demand, the planner can expedite up to 20 units at 6, pay 12 per unserved unit and recover 1 per surplus unit. Demand of 40, 80 and 140 has probability .25, .50 and .25.

| Information at the time of ordering | Order | Expected cost on the three scenarios |
| --- | ---: | ---: |
| Replace demand by its mean, then freeze the order | 85 | 376.25 |
| Optimize one order against the distribution | 120 | 350.00 |
| Know realized demand before ordering | 40, 80 or 140 | 255.00 |

The last row prices perfect information. Only the first two policies are deployable. At the stochastic order the realized costs are 280, 320 and 480. Their weighted sum explains the value 350 without relying on the solver. The JSON includes the recourse quantities, solver termination and feasibility residual. [Worked procurement lesson](notebooks/20_inventory.ipynb)

## Learn the methods

Open the notebooks with `python -m jupyterlab`. A short path through the curriculum is:

1. Compute expected loss with one decision across scenarios. [Decision theory](notebooks/09_decision_theory.ipynb)
2. Derive a discrete tail average and inspect the threshold objective. [VaR and CVaR](notebooks/07_risk_measures.ipynb)
3. Derive procurement recourse, then compare training cost, holdout cost and order variability. [Procurement](notebooks/20_inventory.ipynb) · [Sample-average approximation](notebooks/10_stochastic_programming.ipynb)
4. Translate service levels into constraints and inspect feasible and infeasible solves. [Chance constraints](notebooks/12_chance_constraints.ipynb)
5. Apply the same risk conventions to a capped portfolio and audit the realized wealth ledger. [Portfolio optimization](notebooks/17_portfolio_optimization.ipynb) · [Backtesting](notebooks/18_portfolio_backtesting.ipynb)

All 22 focused notebooks include exercises with executable solutions. The standalone build-along embeds the implementations and checks its answers against the installed package when available. It creates a fresh directory under `notebook_output/` per run. The offline HTML viewer explores saved results without installing Python. [Curriculum](notebooks/README.md) · [Standalone build-along](Build_Stochastic_Opt_Step_by_Step.ipynb) · [Offline viewer](Stochastic_Opt_Demo.html)

## Use the shared solver

For finite actions, `select_decision` accepts an action-by-scenario loss matrix. It supports mean loss, CVaR, additive mean–CVaR, worst loss, minimax regret, exponential certainty equivalent and empirical chance constraints. A separate event matrix lets the planner minimize cost while bounding a stockout or overload frequency.

For continuous decisions, supply one vector of lower and upper bounds and optional linear inequalities and equalities. Scenario loss is the maximum of affine pieces. Use a slope matrix of shape `(scenarios, decisions)` for affine losses, or `(scenarios, pieces, decisions)` for convex piecewise-affine losses. Intercepts have the corresponding scenario and piece axes. Reuse this interface for procurement's three cost regimes or for portfolio loss with slopes equal to minus the scenario returns.

```python
from stochastic_opt.scenario_program import solve_scenario_lp

# Two deliveries share a unit of capacity. Their costs vary by scenario.
fit = solve_scenario_lp(
    [[-1, 0], [0, -2]], [-2, -1],
    bounds=[(0, 1), (0, 1)], A_eq=[[1, 1]], b_eq=[1],
    weights=[.7, .3], criterion="cvar", alpha=.8,
)
assert fit["status"] == "optimal" and fit["feasible"]
assert abs(fit["decision"][0] - 1/3) < 1e-7
assert abs(fit["objective"] + 7/3) < 1e-7
```

- Larger loss is worse. Negative costs and negative risk thresholds are permitted. Probabilities are nonnegative and sum to one. Zero-mass scenarios are excluded from the risk support.
- `alpha` is the confidence level. At .95, CVaR averages the worst .05 probability mass, using part of a boundary atom when necessary. The LP minimizes an unrestricted threshold plus weighted excess losses divided by `1-alpha`. The mean–CVaR criterion is **mean + risk_aversion × CVaR**. [Rockafellar and Uryasev, general loss distributions](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf)
- The continuous solver supports mean, CVaR, mean–CVaR, worst loss and an optional CVaR ceiling. Every reported objective is recalculated from scenario losses. Diagnostics include the HiGHS status, iterations, maximum primal violation and difference from the LP objective. HiGHS uses a feasibility tolerance of `1e-8`. The independent acceptance bound is `1e-7` for constraints and `1e-7 × (1 + |objective|)` for the objective comparison. [Solver](stochastic_opt/scenario_program.py) · [HiGHS termination codes](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html)
- Failed solves raise a `DecisionError` with a specific status and diagnostics. Proven infeasibility, an unbounded LP, and an unsuccessful numerical solve have separate outcomes. The finance experiment retains the status for each affected strategy.

## Out-of-sample experiments

```bash
python -m pytest -q
python -m stochastic_opt study --config configs/fast.json --out outputs/study-fast
python -m stochastic_opt study --config configs/long.json --out outputs/study-long
```

| Profile | Independent replications | Training scenarios per fit | Holdout per law and replication | Observed time / peak process memory |
| --- | ---: | --- | ---: | ---: |
| Fast validation | 10 | 24, 96, 256 | 3,000 | 2.5 s / 112 MiB |
| Longer experiment | 30 | 32, 128, 512, 1,024 | 12,000 | 15.9 s / 166 MiB |

These measurements used an Apple-silicon CPU with native math thread limits set to one. Allow one CPU core, 256 MiB for either study process and about 1 MiB of result files per profile. The full learning environment occupied 644 MiB here. Budget 1 GiB of free disk for the environment and examples. Jupyter kernels, optional browser checks and installation have additional memory requirements.

Each study crosses smooth and bursty demand laws with equal population means. Within a replication, larger training samples extend the smaller ones. All policies face the same independent holdout for a given evaluation law. The CSV retains individual fits, orders, training and evaluation objectives, cost, CVaR, service failure, demand quantile error, paired differences and any failed fits. The JSON summarizes across independent replications, with approximate 95% t intervals and the standard deviation of orders. Physical balance is checked separately from service reliability.

With 1,024 smooth training scenarios, all 30 fitted service policies missed the 10% target on bursty holdouts. Their average failure rate was 15.73%. The smooth model reproduced mean demand closely while underestimating its 95th percentile by 28.64 units. [Replications and summaries](benchmarks/procurement) · [Experimental interpretation and limitations](IMPROVEMENT_REPORT.md)

## Portfolio application

All methods use long-only, fully invested weights and a common per-asset cap. Return targets, risk-free return and loss limits use the scenario horizon. Methods include equal weight, minimum variance, mean–variance, maximum Sharpe, expected log utility, minimum CVaR, mean–CVaR, scenario minimax, finite-grid chance constraints and risk parity.

The Sharpe check searches for **a feasible portfolio** with constant payoffs over positive-mass scenarios. It includes the budget, cap and minimum-return constraint. A positive-excess witness raises `PositiveExcessZeroVariance` and carries the weights. If every feasible portfolio has zero variance and the best such payoff has nonpositive excess, the ratio raises `UndefinedRatio`. Otherwise the solver searches the positive-variance domain and reports a finite ratio on convergence. Multistart Sharpe and risk parity have local numerical optimality scope. A risk-parity residual measures how closely equal contributions were achieved.

Calibration uses exactly `[t-lookback:t]`. Trade before return `t`, then let holdings drift. Every method, including equal weight, pays the first purchase fee and later fees on both buys and sells. If pretrade asset weights are $a$, target weights $w$, fee rate $c$ and post-fee wealth fraction $v$, the self-financing equation is $v+c\sum_i|vw_i-a_i|=1$. Turnover sums traded notional divided by wealth just before each trade. Total fees are expressed in initial-wealth units. Daily performance includes the shorter final holding period. Forecast diagnostics compare gross losses only across complete rebalance horizons.

The benchmark fixes the methods, windows, fees, estimation rules and risk preferences before generating each path. Bootstrap fits draw contiguous, noncircular blocks of whole return rows. GBM fits estimate log drift and shrink covariance on the rolling window. Examine the fitted risk, later realized losses, and net wealth separately. The included histories are synthetic, with an inserted shock and an illustrative weekday calendar. Historical CSV analysis requires point-in-time universe membership and properly adjusted simple returns from the user.

```bash
python -m stochastic_opt finance --methods all --model bootstrap --seed 7 --out outputs/finance
python -m stochastic_opt finance --methods all --model gbm --cost-bps 10 --out outputs/gbm
python -m stochastic_opt finance --csv examples/synthetic_returns.csv --lookback 84 --methods all --out outputs/csv_example
```

CSV columns are `date,asset_a,asset_b,...` with strictly increasing ISO dates, unique headers and finite decimal simple returns greater than −1. Annualization uses 252 observations per year. The example CSV is synthetic.

## Other experiments and validation

```bash
python -m stochastic_opt demo --seed 7 --scenarios 300 --out outputs/demo
python -m stochastic_opt operations inventory --train 300 --test 2000 --out outputs/inventory
python -m stochastic_opt operations scheduling --out outputs/scheduling
python -m stochastic_opt operations capacity --out outputs/capacity
python -m stochastic_opt report outputs/finance/results.json --out outputs/finance.html
python -m stochastic_opt serve --results outputs/finance/results.json
```

The local app listens on loopback, normally at port 8768. Stop it with Ctrl+C. The demo and application commands write detailed JSON, a CSV summary and a self-contained dashboard. The procurement study writes a replication CSV and summary JSON. The scheduling case models precedence and acceleration. The server case models capacity and overflow per interval. Both use independent training and evaluation scenarios.

```bash
python tools/validate_notebooks.py --write-outputs
python tools/run_benchmarks.py
python tools/package_project.py
```

The notebook validator starts a fresh Jupyter kernel per run and also runs the master with package imports blocked. To edit the curriculum, change the notebook generator or worked lessons, run `python tools/build_notebooks.py`, then execute the notebooks again. The legacy benchmark rebuilds its full JSON, HTML and synthetic CSV. Pass `--out outputs/benchmark-repeat` to write a separate copy. The ZIP contains the standalone demo, executed notebooks, compact evidence for both study profiles and a SHA-256 manifest. [Validation commands](VALIDATION.md) · [Improvement report](IMPROVEMENT_REPORT.md) · [MIT license](LICENSE)
