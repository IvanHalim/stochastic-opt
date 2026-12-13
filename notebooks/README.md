# Focused notebook curriculum

For a first pass, work through **09 → 07 → 20 → 10 → 12 → 17 → 18**. This sequence takes one decision from expected cost to tail risk, recourse, sampling uncertainty, feasibility and portfolio accounting. Lessons 01–06 develop the probability and process background. The remaining lessons explore alternative models and objectives. Each exercise has an executable solution.

Install the project with `python -m pip install -e ".[learn]"`. Each lesson can run independently; the master notebook contains the source definitions inline.

1. [Probability and sampling](01_probability_sampling.ipynb) — How does a distributional assumption change simulated outcomes?
2. [Random walks and Brownian motion](02_brownian_motion.ipynb) — Why are increments scaled by the square root of time?
3. [GBM and mean reversion](03_gbm_mean_reversion.ipynb) — Which process matches growth, and which pulls toward a level?
4. [SDEs and Euler–Maruyama](04_stochastic_differential_equations.ipynb) — How does a discretized model differ from exact transitions?
5. [Monte Carlo estimation](05_monte_carlo.ipynb) — What does adding scenarios buy us?
6. [Correlation, bootstrap and scenarios](06_scenarios_bootstrap.ipynb) — What breaks if assets are sampled independently?
7. [Variance, VaR and CVaR](07_risk_measures.ipynb) — Why is a tail quantile not the same as a tail average?
8. [Utility and risk aversion](08_utility_risk_aversion.ipynb) — When is a higher expected cost a rational choice?
9. [Decision theory and minimax regret](09_decision_theory.ipynb) — Can two cautious decision rules disagree?
10. [Sample-average approximation](10_stochastic_programming.ipynb) — How does a first-stage decision depend on its scenario sample?
11. [Scenario robust optimization](11_robust_optimization.ipynb) — What exactly is covered by a worst-case decision?
12. [Empirical chance constraints](12_chance_constraints.ipynb) — Does satisfying a sample constraint guarantee future reliability?
13. [Simulation-based optimization](13_simulation_optimization.ipynb) — How can shared random scenarios improve comparisons?
14. [Backtesting and walk-forward validation](14_walk_forward.ipynb) — Which observations may a decision use?
15. [Stress testing and sensitivity](15_stress_sensitivity.ipynb) — Which assumptions drive the result?
16. [Financial market modeling](16_financial_models.ipynb) — What is calibrated, and what is assumed?
17. [Risk-aware portfolio optimization](17_portfolio_optimization.ipynb) — How do objectives change weights?
18. [Portfolio backtesting and comparison](18_portfolio_backtesting.ipynb) — Does a fitted allocation remain good on unseen returns?
19. [Financial stress testing](19_financial_stress.ipynb) — How does a decision respond outside its fitted distribution?
20. [Inventory decisions under demand uncertainty](20_inventory.ipynb) — How does shortage aversion change the order?
21. [Stochastic project scheduling](21_project_scheduling.ipynb) — How do parallel uncertain tasks affect the finish date?
22. [Server capacity planning](22_server_capacity.ipynb) — How much capacity buys a desired reliability level?
