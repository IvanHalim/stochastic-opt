# Improving the stochastic optimization laboratory

The lab now solves continuous, scenario-dependent cost problems through one shared linear-programming interface. Procurement supplies a worked two-stage example with verifiable information values. Portfolio allocation uses the same interface for its tail-risk and worst-case methods. The capped maximum-Sharpe reproduction has a finite solution with weights **[0.6, 0.4]** and Sharpe **5/6**.

## Baseline findings

The starting checkout was clean at `b123bc7`. The review covered the package, notebook generator and generated cells, tests, CLI and reporting code, scenario generators, CI, validation tools and saved experiments. An isolated archive of that commit supplied the source for the baseline executions.

- **Previous work reproduced.** All 61 tests passed from source and from a separately installed baseline wheel. All 22 focused notebooks and the master in both modes passed in real Jupyter kernels. The offline and live browser checks passed. The three seeds and two scenario models produced 60 completed backtests. All 54 operational policy rows matched the saved choices and statuses. The largest absolute difference between old and reproduced portfolio net total returns was $7.26\times10^{-9}$. The full finance and inventory records reproduced exactly on a second run in this environment. The previous Linux finance digest differed from the macOS digest, as expected for an environment-specific numerical record. [Baseline evidence](benchmarks/baseline/validation.json) · [Original summary](benchmarks/baseline/original_summary.csv) · [Reproduction digest](benchmarks/baseline/reproduced.json)
- **Generic decisions and application scope.** The reusable selector accepted an action-by-scenario matrix. Continuous CVaR and minimax LP construction lived inside the portfolio solver. Inventory already considered 33 order quantities, capacity used 12 integer choices and scheduling compared three acceleration plans. These remain useful finite models. They provided limited evidence about optimizing a continuous feasible set or valuing recourse.
- **Sharpe rejected the supplied example.** A test on individual covariance diagonals raised `InfeasibleDecision` before the optimizer examined the cap. The numerical branch also classified unsuccessful termination as infeasibility. Offsetting risky assets could create a constant portfolio without any constant individual asset.
- **Scenario construction and reporting.** A partial bootstrap block inherited the full block's starting range. From a two-row history of .01 and .09 with horizon one, all eight seeded draws were .01. Summary CSV rows also omitted the seed and scenario model. Their comparisons required consulting the full JSON.
- **Teaching and evidence.** All 22 focused lessons had three code cells, including setup. The original demonstrations and exercises covered a broad curriculum, but most exercises lacked worked solutions. The baseline had independent operations holdouts and several finance seeds. It lacked a replicated continuous SAA experiment crossing training size with deliberate distributional misspecification.

## Shared decision and risk contracts

For $x$ in a bounded or linearly constrained feasible set, a scenario can supply either an affine loss or a convex piecewise-affine loss $L_s(x)=\max_k(a_{sk}^Tx+b_{sk})$. The LP uses one common decision vector and one variable $z_s$ satisfying $z_s\geq a_{sk}^Tx+b_{sk}$ for every piece. It supports mean, CVaR, additive mean–CVaR and maximum supported loss, plus an optional CVaR ceiling. Bounds can have open ends. Affine losses recover the portfolio LPs. Multiple pieces recover the value of optimal procurement dispatch. This kept both applications on one solver interface. [Solver and diagnostics](stochastic_opt/scenario_program.py)

Probabilities, sign conventions, inverse-CDF VaR and fractional-mass CVaR are shared. At 90% confidence, losses 0, 4 and 12 with probabilities .70, .25 and .05 have VaR 4 and CVaR 8. The upper tail consumes .05 at 12 and only .05 at 4. An unrestricted quantile variable permits negative CVaR. The equal-probability quantile calculation now compares against exact empirical ranks, including the .80 boundary with ten observations. For nonuniform masses a CDF comparison within roundoff is resolved with exact decimal fractions. With masses [.70, .10, .20], the .80 quantile is the second outcome. Increasing confidence to the next representable float moves it to the third. Finite-action chance constraints can bound a separately supplied event while minimizing loss. [Risk implementation](stochastic_opt/risk.py) · [Executable tail calculation](notebooks/07_risk_measures.ipynb)

The LP returns the decision, objective in original units, status, feasibility and diagnostics. After termination it recomputes losses, the objective, inequalities, equalities, variable bounds and any CVaR ceiling. Tests compare against independently summed tails, a constrained two-dimensional grid, an explicit recourse LP and injected time-limit and false-success results. An infeasible model, an unbounded objective and a failed solver have distinct exception types. [Independent formulations](tests/test_scenario_program.py)

## Sharpe and related numerical cases

For supported scenario rows, constant payoffs require $(R_s-R_1)^Tw=0$. The code computes a basis of this system and maximizes expected excess return on its intersection with the actual feasible set. A capped-simplex maximum-return calculation checks the return target separately. A proposed zero-risk witness must also pass a check against the original scenario differences.

| Outcome | Observed or specified behavior |
| --- | --- |
| Capped two-asset example | Both assets have mean .01. The second asset has standard deviation .03. Its minimum feasible weight is .4, giving portfolio standard deviation .012 and finite Sharpe .833333… |
| Feasible constant positive excess payoff | `PositiveExcessZeroVariance` carries witness weights and excess return. This applies both to the uncapped constant asset and to a hedge of two varying assets |
| Every feasible allocation constant, best excess nonpositive | `UndefinedRatio`. A constant, nonpositive-excess allocation elsewhere in a feasible set can coexist with a valid risky solution |
| Infeasible cap or return target | `InfeasibleDecision`. For an unattainable return target, the maximum feasible mean is included |
| Numerical failure | `SolverFailure` retains termination or post-check diagnostics. The experiment exports the status and reason |

The finite ratio uses scenario dispersion directly, with dimensionless scaling for the numerical search. Regression cases include tiny genuine volatility, a minimum-return constraint that excludes a constant portfolio, zero-mass worlds, a finite negative ratio, an analytic interior tangency portfolio and forced solver failure. Risk parity can report a nonzero residual with a constant asset. Its normalized contributions require a positive-variance portfolio. Direct comparison against 10,001 grid points for each of 64 independently generated weighted two-asset cases gave a largest grid advantage of $4.45\times10^{-16}$ or less. The finite Sharpe and parity solvers remain multistart numerical searches. [Focused regressions](tests/test_sharpe.py)

## Two-stage procurement

The model commits one scalar regular order $q$ before demand. After observing its own period demand $d_s$, a scenario expedites $e_s$, leaves $u_s$ units unserved and returns $v_s$ surplus units. Its balance is $q+e_s+u_s=d_s+v_s$. Emergency supply is capped. All flows are nonnegative. Paying for unserved demand gives complete physical recourse even when a service target is infeasible. A fixed order can be dispatched against any new observation. The evaluator rejects a vector of scenario-specific advance orders. [Application](stochastic_opt/applications/procurement.py)

With demand [40, 80, 140] and probabilities [.25, .50, .25], the stochastic policy orders 120 and costs 350 in expectation. The expected-demand order of 85 costs 376.25 on that same law. A planner allowed to see demand before ordering would cost 255. The value of the stochastic solution is 26.25 and the expected value of perfect information is 95. The clairvoyant solution is a lower bound. A separate extensive-form LP with one shared order column and three recourse variables per scenario verifies both the order and the flows. [Worked derivation and cost curves](notebooks/20_inventory.ipynb)

## What generalized

The two synthetic laws both have mean demand 80. Smooth demand is lognormal. Bursty demand adds 85 units with probability .12 and reduces base demand to preserve the mean. The simulation fixes these laws and the policies before evaluation. Each replication has distinct training and evaluation random streams. Training samples are nested across sizes. Frozen policies are paired on common test outcomes. Reported intervals use the replication as the sampling unit. They combine training and finite-holdout variability conditional on the generative assumptions.

![Order dispersion, demand quantile error and service failure across training sizes](benchmarks/procurement/generalization.svg)

Each panel evaluates on bursty demand. The left panel shows the SD of the expected-cost order. The middle panel subtracts the held-out 95th demand percentile from its training estimate. The right panel shows the held-out failure frequency of the service-constrained policy. Bars are approximate 95% intervals for the replication mean. The service target is 10%. The burst-trained service estimate at 32 scenarios conditions on 29 successful fits. [Plot source](tools/plot_study.py)

**Long profile, burst training and burst evaluation, 1,024 training scenarios.** Values are means over 30 fits with 12,000 evaluation observations each. CVaR averages the worst 5% of realized costs in each replication.

| Policy | Advance order | Order SD | Held-out mean cost | Held-out CVaR | Unserved-demand frequency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expected-demand order | 80.28 | 1.00 | 355.93 | 1,282.15 | 20.6% |
| Mean-cost SAA | 98.73 | 2.62 | 348.14 | 1,116.06 | 14.7% |
| Mean + 0.5 × CVaR | 140.00 | 0.00 | 376.25 | 745.65 | 4.5% |
| Mean cost with a 10% training service limit | 118.21 | 2.89 | 355.37 | 940.76 | 9.9% |

- **Estimation variability mattered.** At 32 scenarios, the matched mean-cost SAA policy's paired holdout cost difference against the expected-demand policy was −3.11, with approximate 95% interval [−7.38, 1.15]. That comparison was inconclusive. At 1,024 scenarios the difference was −7.80 [−8.34, −7.25]. Its order SD fell from 17.45 to 2.62. The risk-sensitive policy reached the advance-order cap in all 30 large fits and paid higher mean cost for a lower tail cost.
- **Scenario quality mattered after the LP converged.** At 1,024 smooth training scenarios and bursty evaluation, the demand mean error was −0.03 units [−0.42, 0.36], while the 95th-percentile error was −28.64 [−29.73, −27.54]. The mean-cost policy's fitted objective averaged 307.45 and its held-out objective averaged 348.61. The service-constrained policy missed the 10% held-out target in all 30 replications, averaging 15.73% failures.
- **An empirical constraint has sampling error even under the matched law.** The matched large service plans met the held-out frequency target in 19 of 30 replications. One burst-trained service fit at size 32 was infeasible. Its status appears under both evaluation laws. Across both study profiles the largest reported LP violation was $4.55\times10^{-13}$ or less, and the largest dispatch balance residual was below $2.85\times10^{-14}$.
- **The fast run shows the same distinction with lower precision.** The matched mean-cost policy's paired interval included zero at 24 scenarios and was [−10.18, −6.38] at 256. Both profiles retain complete replication records and group summaries, including the number of successful fits. [Fast evidence](benchmarks/procurement/fast) · [Long evidence](benchmarks/procurement/long)

## Portfolio evidence and teaching changes

Past-only estimation, the exclusive window endpoint, the initial cash purchase, weight drift and self-financing fees survived the audit. A new independent dollar ledger checks the equal-weight benchmark, total two-sided traded notional, fees and a truncated final period. Calibration uses the full intended investment horizon on every decision date. The new forecast record pairs each complete gross holding-period loss with its contemporaneous expected loss and VaR. Daily historical risk uses net returns. Tests perturb future market observations and procurement holdouts and check that the earlier decisions stay fixed. The partial-block bootstrap fix makes the last history rows eligible for short draws. [Accounting tests](tests/test_backtesting.py) · [Training/evaluation isolation](tests/test_study.py)

For the fixed bootstrap minimum-CVaR policy, net total return minus the equal-weight benchmark was **+11.55, −2.23 and +6.59 percentage points** on seeds 7, 11 and 19. Its daily realized CVaR was lower on all three. On the first path it nevertheless exceeded its fitted 95% holding-period VaR on three of eight complete periods. Those are different quantities at different horizons. Both scenario models use the same three market histories. We show path-level pairs and raw forecast counts because rolling calibration windows overlap and the daily observations can be dependent. The experiment supports conclusions about these synthetic paths only. [Paired finance results](benchmarks/portfolio_pairs.csv)

The master and all 22 focused notebooks were retained. Every focused lesson now has an executable exercise solution. Seven central lessons contain additional derivations or worked investigations. Examples include threshold minimization versus explicit tail mass, a clairvoyant timing error, the capped Sharpe failure, a service limit that becomes impossible and plots of order instability. The generated master includes the shared solver and procurement implementation inline. Source hashes also cover the two curriculum generators. [Curriculum and reading order](notebooks/README.md)

## Validation commands and outcomes

The source and build validation ran on macOS arm64 with Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. The table gives the executed commands with the project environment's interpreter abbreviated to `python`. The validation record gives paths, local browser configuration, environment flags, package installation commands and the original baseline procedure. [Full command record](VALIDATION.md)

| Command | Observed outcome |
| --- | --- |
| `python -m pytest -q --junitxml=/private/tmp/stochopt-final-tests.xml` | 84 passed in 7.52 s |
| `python tools/build_notebooks.py` then `python tools/validate_notebooks.py --write-outputs` | 38 master code cells per run, 96 focused code cells, all executed in fresh Jupyter kernels |
| `python tools/run_benchmarks.py` | 60 complete backtests and nine operations cases. Seed-7 finance and inventory reconstructions matched the complete records |
| `python -m stochastic_opt study --config configs/fast.json --out benchmarks/procurement/fast` | 480 policy/evaluation rows in 2.51 s, peak process RSS 112 MiB |
| `python -m stochastic_opt study --config configs/long.json --out benchmarks/procurement/long` | 1,920 rows in 15.90 s, peak process RSS 166 MiB. Both profiles matched fresh repeats in both exported files |
| `python tools/plot_study.py` | Rebuilt the figure from the long-profile summary |
| `python tools/validate_browser.py --browser-config /private/tmp/stochopt-chrome.json` | Offline/live views, mobile layout, failed-solve reason, downloads and local experiments passed. Zero observed JavaScript errors or external requests |
| `python -m build --outdir /private/tmp/stochopt-build` then clean wheel installation and `python -m pip check` | sdist and wheel built. Dependencies checked. Installed CLI produced the four-case demo and the procurement reference values |
| `python -m pytest -q --import-mode=importlib "$ROOT/tests" --junitxml=/private/tmp/stochopt-wheel-tests.xml` from outside the checkout | 84 passed against the installed wheel |
| `python tools/package_project.py` | Verified all 89 archive members. From the extracted copy, 84 tests passed and the fast study and legacy benchmark reproduced |

All nine revised CLI experiment/export commands and both server startup checks have individual entries. The ZIP includes the notebooks with outputs, offline demo, fit-level study evidence, compact legacy benchmark results, source, tests and configuration. The full legacy JSON and its duplicate benchmark dashboard regenerate with the benchmark script. [CLI ledger](benchmarks/cli_validation.json) · [Installed package checks](benchmarks/package_validation.json) · [Repeat-run digests](benchmarks/study_validation.json)

## Remaining limitations and high-value next steps

1. **Decision models.** The continuous formulation requires convex piecewise-affine losses and linear first-stage constraints. Procurement has one product, one planning period and divisible quantities. A shared budget across several products would exercise coupling in the operational application. Integer lots and multistage uncertainty would require different formulations.
2. **Sampling evidence.** The procurement laws and prices are known synthetic specifications. Tail estimation still rests on relatively few observations in small fits. A temporally correlated demand stream, fit on past data and scored on future blocks, would test the service results under dependence and parameter estimation. The current t intervals are approximate and describe successful fits when a model is infeasible on other replications.
3. **Market evidence.** The synthetic universe has three assets and the legacy comparison has three independent paths. A historical extension needs documented corporate actions, delistings, point-in-time universes and a nested chronological selection period if hyperparameters are tuned. Current fees are proportional, and allocation objectives omit transaction costs, market impact and taxes.
4. **Numerics and portability.** HiGHS checks finite-model primal feasibility at stated tolerances. Ratio optimization uses rank tests and multistart SLSQP, so nearly dependent scenario directions and badly scaled inputs deserve sensitivity checks. The available machines for this delivery covered one operating system and Python version. The configured external CI matrix remains a follow-up.
