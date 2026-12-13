"""Generate the inline build-along and 22 substantive, executable topic lessons."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap
from worked_lessons import WORKSHOPS, SOLUTIONS
ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'stochastic_opt'
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(text).strip()))
def code(text):cells.append(dict(cell_type='code',metadata={},source=textwrap.dedent(text).strip(),execution_count=None,outputs=[]))
class Standalone(ast.NodeTransformer):
    def visit_ImportFrom(self,node):return None if node.level else node

def defs(module,*names):
    tree=ast.parse((PACKAGE/(module+'.py')).read_text())
    chosen=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(chosen)==len(names),(module,names)
    code('\n\n'.join(ast.unparse(ast.fix_missing_locations(Standalone().visit(n))) for n in chosen))

def save(path,items):
    for i,c in enumerate(items):c['id']=f'lesson-{i+1:03}'
    nb=dict(cells=items,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3 (ipykernel)',language='python',name='python3'),language_info=dict(name='python')))
    if path.name.startswith('Build_'):
        nb['metadata']['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PACKAGE.rglob('*')) if p.is_file() and p.suffix in ('.py','.html')}
        for filename in ['tools/build_notebooks.py','tools/worked_lessons.py']:
            nb['metadata']['source_sha256'][filename]=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
    path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')

md(r'''# Build Stochastic Opt, step by step
**Model uncertainty → simulate outcomes → measure risk → choose a decision → test it on unseen outcomes.**

We develop the same expected-loss and tail-risk objectives for reserving supplies and allocating a portfolio. Inventory, uncertain project duration and server capacity provide further examples of finite decisions. The code below contains the real implementations inline and runs without importing the project package.

Read each explanation, predict what will happen, then run its code. The companion `notebooks/` directory contains the 22 focused lessons from the proposed curriculum. Those lessons use the package; this master notebook builds it from its constituent definitions.

The default run is offline and uses **synthetic data**, never presented as market history. You can later load a CSV of historical simple returns. A successful simulation tests the model and accounting; it does not establish that the model predicts the world.''')
md(r'''## 1. Environment and conventions
Install once: `python -m pip install numpy scipy matplotlib jupyterlab nbformat`. Open this notebook using `python -m jupyterlab`, then choose **Restart Kernel and Run All**.

A loss is larger when an outcome is worse; a negative loss is a gain. Returns are simple decimal returns (`0.01` means 1%). Portfolio scenario parameters share one horizon. Annualized process parameters use an explicit time step. Initial wealth is one and is included in drawdown calculations.

Each run writes its own directory. Random generators are local and seeded. The local web server stays off unless you explicitly enable it.''')
code(r'''from pathlib import Path
from datetime import date, timedelta
from dataclasses import dataclass, astuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import csv, hashlib, io, json, math, platform, sys, threading, time, uuid
import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import linprog, minimize, brentq
from scipy.stats import norm, t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, SVG, HTML
__version__ = "0.2.0"
RUN_DIR = Path.cwd()/"notebook_output"/"stochastic_opt"/("run_"+uuid.uuid4().hex[:8])
RUN_DIR.mkdir(parents=True,exist_ok=False)
def show_figure(figure,name):
    target=RUN_DIR/name
    figure.savefig(target,format="svg",bbox_inches="tight")
    display(SVG(data=target.read_text()));plt.close(figure)
print("Ready:",np.__version__,scipy.__version__)''')
md(r'''## 2. Contracts before computations
A covariance matrix must be symmetric and positive semidefinite. Scenario probabilities must be nonnegative and sum to one. Portfolio weights are long-only, fully invested and capped. We reject malformed input instead of letting it silently change the experiment.

The covariance square root uses an eigendecomposition, so singular covariance is supported. Only tiny negative eigenvalues within numerical tolerance are clipped.''')
defs('validation','positive_int','array','probabilities','covariance_root','returns_array','portfolio_weights')
md(r'''## 3. Distributions and Monte Carlo precision
Different distributions encode different assumptions. A normal random variable can be negative; a lognormal variable is positive; a Poisson variable counts events; a Student-t variable can have heavy tails. Not every Student-t distribution has finite variance.

The standard error of an IID sample mean is $s/\sqrt{N}$. An interval describes sampling uncertainty conditional on the model, not model correctness. For event rates, a Wilson interval remains informative even when no failures are observed.''')
defs('distributions','sample_distribution')
defs('simulation','monte_carlo_mean','wilson_interval','paired_difference')
code(r'''samples=sample_distribution("normal",size=5000,seed=11,loc=10,scale=2)
summary=monte_carlo_mean(samples)
print(summary)
print("Zero failures in 100 independent trials:",wilson_interval(0,100))
assert summary["interval"][0] < summary["mean"] < summary["interval"][1]
# Predict: does zero observed failures prove zero failure probability?''')
md(r'''## 4. Brownian motion, GBM and mean reversion
Brownian increments over $\Delta t$ have variance $\Delta t$. For correlated geometric Brownian motion,

$$\log(S_{t+\Delta t}/S_t)=(\mu-\tfrac12\operatorname{diag}\Sigma)\Delta t+L\sqrt{\Delta t}\,Z,$$

where $LL^T=\Sigma$. These are exact transitions at observation times under the constant-parameter GBM model. The $-\sigma^2/2$ term distinguishes log growth from arithmetic drift.

Ornstein–Uhlenbeck uses exact Gaussian transitions too. Euler–Maruyama is a generic scalar approximation; finite steps can introduce bias or violate positivity. It is included to expose that distinction.''')
defs('processes','simulation_shape','brownian_paths','gbm_paths')
defs('processes','ou_paths','euler_maruyama','calibrate_gbm')
code(r'''brownian=brownian_paths(paths=2000,steps=100,dt=.01,seed=4)
print("Brownian terminal mean / variance:",brownian[:,-1].mean(),brownian[:,-1].var())
paths=gbm_paths([100],[.07],[[.04]],paths=300,steps=100,dt=.01,seed=4)
mean_reverting=ou_paths(initial=2,mean=1,theta=1.2,sigma=.25,paths=300,steps=100,dt=.01,seed=4)
fig,axes=plt.subplots(1,3,figsize=(12,3.4))
for ax,data,title in zip(axes,[brownian,paths[:,:,0],mean_reverting],["Brownian motion","Geometric Brownian motion","Mean reversion"]):
    ax.plot(np.linspace(0,1,101),data[:15].T,alpha=.6);ax.set_title(title);ax.set_xlabel("Time")
show_figure(fig,"01_processes.svg")''')
md(r'''## 5. Scenarios from observations
Calibration uses log returns to estimate GBM parameters. Diagonal covariance shrinkage is explicit. The moving-block bootstrap samples contiguous blocks of **whole return rows**, preserving cross-asset co-movement and some short-range temporal dependence. Compounding uses products, not sums of simple returns.

Neither approach models all tail risks or regime changes. We will compare them and stress the selected decisions separately. A test window must never enter calibration or bootstrap sampling.''')
defs('simulation','block_bootstrap','return_scenarios')
code(r'''small_history=np.array([[.01,.02],[-.02,.01],[.03,-.01],[.01,.01],[0,.02]])
bootstrap=block_bootstrap(small_history,scenarios=100,horizon=3,block_size=2,seed=9)
print("Scenario shape:",bootstrap.shape)
constant=np.tile([.01,.02],(10,1))
assert np.allclose(block_bootstrap(constant,5,3,2),(1+np.array([.01,.02]))**3-1)''')
md(r'''## 6. VaR, CVaR and utility
For loss $L$, VaR is a quantile. CVaR averages exactly the worst $1-\alpha$ probability mass. With discrete scenarios, the quantile boundary may require fractional mass:

$$\operatorname{CVaR}_\alpha(L)=\eta+\frac{\mathbb E[(L-\eta)^+]}{1-\alpha},\quad\eta=\operatorname{VaR}_\alpha(L).$$

Averaging every observation greater than or equal to VaR can produce the wrong answer when there are ties or non-integer tail counts. CVaR may be negative when even the bad outcomes are gains. Exponential loss certainty-equivalent is an alternative risk preference, with a risk-neutral limit as aversion approaches zero.''')
defs('risk','weighted_quantile','loss_objective','var_cvar','loss_summary','exponential_certainty_equivalent','empirical_violation')
code(r'''tail=var_cvar([0,10],alpha=.9,weights=[.95,.05])
print("Weighted discrete example:",tail)
assert tail["var"]==0 and np.isclose(tail["cvar"],5)
assert np.isclose(var_cvar([0,1,2,3],.6)["cvar"],2.625)
assert var_cvar([-3,-2],.5)["cvar"]==-2
print("Risk-neutral / risk-averse loss:",exponential_certainty_equivalent([0,10],0),exponential_certainty_equivalent([0,10],.2))''')
md(r'''## 7. A domain-independent decision engine
Represent each candidate decision as one row of losses over the same scenarios. Expected loss, CVaR, exponential utility, scenario minimax and minimax regret are different objectives. An empirical chance constraint filters candidates before minimizing expected loss.

A finite search gives an optimum **over the supplied candidates and scenarios**. Scenario minimax is not protection against every possible future. Empirical feasibility is not a population guarantee. Use independent evaluation to see how either claim transfers.''')
defs('scenario_program','DecisionError','InfeasibleDecision','UnboundedObjective','SolverFailure','check_lp')
defs('optimization','select_decision','simplex_grid')
defs('evaluation','evaluate_decision')
code(r'''losses=np.array([[0,10],[4,4],[10,0]])
for criterion in ["mean","cvar","worst","minimax_regret","utility","chance"]:
    selected=select_decision(losses,criterion,alpha=.8,risk_aversion=.1,threshold=3,epsilon=.5)
    print(criterion,"→ candidate",selected["index"],"objective",selected["objective"])
# Exercise: change scenario probabilities. Which criterion intentionally ignores those probabilities?''')
md(r'''### Continuous decisions and the cost of information

A planner chooses one vector $x$ before observing demand. Scenario $s$ has cost
$L_s(x)=\max_k(a_{sk}^T x+b_{sk})$. Introduce one cost variable $z_s$ and require it to
exceed every affine piece. Minimizing a monotone function of these costs gives the same
optimal value as using the maximum directly. This also works for CVaR, whose objective
can be flat away from the tail. Recompute actual losses from $x$ after solving.

For procurement, order $q$ units at 3 before demand arrives. After observing $d$, buy up to
20 emergency units at 6, charge 12 per unmet unit and credit surplus at 1. The regular supplier caps advance orders at 140 units. The same $q$ applies in every outcome and
must satisfy $0\le q\le140$. For $q>d$ the cost is $2q+d$. For $q\le d\le q+20$ it
is $-3q+6d$. With unmet demand it is $-9q+12d-120$. At their boundaries the lines meet.

Work out demand 40, 80 and 140 with masses .25, .50 and .25. Compare solving at mean
demand, solving the distribution and learning demand before placing the order.''')
defs('scenario_program','solve_scenario_lp')
defs('applications/procurement','Procurement')
code(r'''supplier=Procurement()
demand=np.array([40.,80.,140.]); mass=np.array([.25,.5,.25])
plan=supplier.solve(demand,mass)
flows=supplier.recourse(plan['order'],demand)
information=supplier.references(demand,mass)
print("Order",plan['order'],"costs",flows['cost'],"LP residual",plan['diagnostics']['max_violation'])
print(information)
assert np.allclose(flows['cost'],[280,320,480]) and np.isclose(plan['objective'],350)
assert information['vss']==26.25 and information['evpi']==95
assert np.allclose(plan['order']+flows['expedited']+flows['unserved'],demand+flows['surplus'])''')
md(r'''## 8. Portfolio optimization as an application
The same loss convention becomes $L_s(w)=-r_s^Tw$ with $w\ge0$ and $\sum_i w_i=1$. For minimum CVaR, introduce an unrestricted quantile variable $\eta$ and nonnegative excess losses $u_s$:

$$\min\;\eta+\frac{1}{1-\alpha}\sum_s p_su_s,\qquad -r_s^Tw-\eta\le u_s.$$

`eta` must be allowed below zero. Optional return and CVaR limits are checked again after solving. Scenario minimax is another LP. Minimum variance, mean–variance and expected log utility use convex numerical formulations. Maximum Sharpe and risk parity use multi-start numerical optimization and do not claim a global optimum. Chance-constrained portfolios use an explicitly finite simplex grid.

All parameters refer to the scenario horizon. Transaction costs are evaluated in the backtest, not included in these allocation objectives.''')
defs('optimization','PositiveExcessZeroVariance','UndefinedRatio','_unit_scale','_return_constraints','_ratio_domain','portfolio_solution')
code(r'''PORTFOLIO_METHODS=('equal_weight','min_variance','mean_variance','max_sharpe','expected_utility','min_cvar','mean_cvar','robust','chance','risk_parity')
scenario_returns=np.array([[.10,-.10],[-.10,.10],[.05,.05]])
allocation=portfolio_solution(scenario_returns,"min_cvar",alpha=.8)
print(allocation)
assert np.allclose(allocation["weights"],[.5,.5])
assert abs(allocation["risk"]["cvar"])<1e-8''')
md(r'''## 9. Self-financing fees and a chronological backtest
At decision index t, fit only on `[t-lookback:t]`. Trade before observing return t. Hold the resulting positions until the next rebalance, letting their weights drift with asset performance.

If pre-trade asset weights are a, target post-fee weights are w, cost rate is c and remaining wealth fraction is v, solve

$$v+c\sum_i|vw_i-a_i|=1.$$

This accounts for fees on actual traded notional. Starting from cash has a purchase fee; a complete asset-to-asset switch pays for both sale and purchase. Initial wealth belongs in the equity curve, otherwise first-trade costs can disappear from drawdown.''')
defs('evaluation','performance','stress_portfolio')
defs('backtesting','rebalance_fraction','walk_forward')
code(r'''entry=rebalance_fraction([0,0],[1,0],.01)
switch=rebalance_fraction([1,0],[0,1],.01)
assert np.isclose(entry["invested_fraction"],1/1.01)
assert np.isclose(switch["invested_fraction"],.99/1.01)
print("Cash entry:",entry,"\nFull switch:",switch)
constant_history=np.array([[0,0],[0,0],[.1,0],[.1,0],[.1,0]])
held=walk_forward(constant_history,"equal_weight",lookback=2,rebalance_every=5,scenarios=20,cost_rate=0)
assert np.isclose(held["performance"]["equity"][-1],.5*1.1**3+.5)
print("Buy-and-hold equity:",held["performance"]["equity"])''')
md(r'''## 10. Build the finance case study
Our generated history has three hypothetical assets and an inserted regime shock. It is labeled synthetic in every output. CSV import instead accepts `date,asset_a,asset_b,...` with decimal simple returns, strictly increasing ISO dates, no missing values and returns above -100%.

The initial allocation snapshot uses the first training window. Each rolling backtest then makes its own later decisions from past observations. Stress shocks are hypothetical changes applied to the initial allocation and have no assigned probabilities.''')
defs('applications/finance','synthetic_history','read_returns_csv','write_returns_csv','finance_experiment')
code(r'''history=synthetic_history(252,seed=7)
finance=finance_experiment(history,seed=7,lookback=84,scenarios=150)
write_returns_csv(history,RUN_DIR/"synthetic_returns.csv")
for result in finance["backtests"]:
    if result["status"]=="completed":
        metrics=result["performance"]
        print(result["method"],"net return",round(metrics["total_return"],4),"drawdown",round(metrics["max_drawdown"],4))
fig,ax=plt.subplots(figsize=(9,4))
for result in finance["backtests"]:
    if result["status"]=="completed":ax.plot(result["performance"]["equity"],label=result["method"])
ax.set(xlabel="Held-out observation",ylabel="Wealth after fees",title="Synthetic walk-forward comparison");ax.legend()
show_figure(fig,"02_walk_forward.svg")''')
md(r'''## 11. Test for look-ahead leakage
A strong invariant is that changing future returns must not alter earlier decisions. We perturb later data, rerun the complete pipeline and compare the earlier allocations and training hashes. This does not detect every possible data-quality bias, but it directly tests the fitting boundary.

Backtests also depend on point-in-time asset selection, corporate-action treatment and delisted assets. CSV validation cannot reconstruct missing historical provenance.''')
code(r'''original=history["returns"][:150]
changed=original.copy();changed[120:]=-.20
before=walk_forward(original,"min_cvar",lookback=63,rebalance_every=21,scenarios=70,seed=4)
after=walk_forward(changed,"min_cvar",lookback=63,rebalance_every=21,scenarios=70,seed=4)
for a,b in zip(before["rebalances"],after["rebalances"]):
    if a["test_index"]<=120:
        assert np.allclose(a["weights"],b["weights"])
        assert a["training_sha256"]==b["training_sha256"]
print("Future-data perturbation check passed.")''')
md(r'''## 12. Inventory, project duration and server capacity
Now reuse the decision engine without portfolio-specific concepts.

- **Inventory:** buy before demand is known; sales, salvage and shortage costs determine realized loss. The unconstrained newsvendor critical fractile is a useful independent check.
- **Scheduling:** uncertain task durations flow through a dependency DAG. Acceleration decisions change durations and upfront cost; late completion incurs a penalty. This model has no shared-resource scheduling constraints.
- **Capacity:** choose server count before interval demand arrives. Pay for servers and unserved load. This is an interval-capacity model, not a queueing latency simulator.

Each application draws independent training and test scenarios. The chance policy limits the training rate of a relevant event—stockout, lateness or overload—while minimizing mean cost.''')
defs('applications/operations','inventory_losses','inventory_critical_fractile','project_completion','schedule_losses','capacity_losses')
defs('applications/operations','operations_experiment')
code(r'''operations=[operations_experiment(kind,seed=7,train_size=200,test_size=700) for kind in ["inventory","scheduling","capacity"]]
for case in operations:
    print("\n",case["kind"],"—",case["event"])
    for result in case["rows"]:
        if result["status"]=="selected":
            print(result["criterion"],result["action"],"test mean",round(result["test_risk"]["mean"],2),"event rate",round(result["event_probability"],3))
assert np.isclose(inventory_critical_fractile(),.7)
assert np.allclose(project_completion([[2,3,5,1]],[[],[0],[0],[1,2]]),[8])''')
md(r'''## 13. Compare preferences on paired unseen outcomes
Using the same held-out demand for different decisions makes a paired loss difference meaningful. The interval below describes sampling variability under this synthetic demand model. It is not a certificate that the preferred decision is best under other distributions.

A decision can have a higher mean cost and a lower tail cost. Risk aversion expresses a trade-off rather than an algorithm being universally superior.''')
code(r'''inventory=operations[0]
a=np.array(inventory["selected_loss_samples"]["mean"])
b=np.array(inventory["selected_loss_samples"]["cvar"])
print("Mean-loss decision minus CVaR decision:",paired_difference(a,b))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
axes[0].hist(a,bins=25,alpha=.6,label="Mean-loss policy");axes[0].hist(b,bins=25,alpha=.6,label="CVaR policy");axes[0].legend();axes[0].set_title("Held-out inventory loss")
selected=[r for r in inventory["rows"] if r["status"]=="selected"]
axes[1].barh([r["criterion"] for r in selected],[r["event_probability"] for r in selected]);axes[1].set_title("Held-out stockout frequency")
show_figure(fig,"03_inventory_risk.svg")''')
md(r'''## 14. Export evidence and build the application
A report keeps model settings, seeds, solver status, allocations, realized results, training-window hashes and limitations. JSON preserves the detail; CSV supports analysis elsewhere.

The HTML viewer below is complete source, with no external scripts or fonts. It distinguishes offline exploration from running new local experiments. The same template is used by the package server.''')
defs('report','make_bundle')
html=(PACKAGE/'web/index.html').read_text();assert "'''" not in html
code("DASHBOARD_TEMPLATE = r'''"+html+"'''")
source=(PACKAGE/'report.py').read_text();source=source[source.index('def render_dashboard'):]
source=source.replace("(Path(__file__).parent/'web/index.html').read_text(encoding='utf-8')","DASHBOARD_TEMPLATE")
code(source)
code(r'''bundle=make_bundle([finance]+operations)
save_outputs(bundle,RUN_DIR)
print("Saved results.json, summary.csv and dashboard.html")
import html as html_escape
display(HTML('<iframe title="Stochastic decision lab" style="width:100%;height:720px;border:1px solid #ddd" srcdoc="'+html_escape.escape((RUN_DIR/"dashboard.html").read_text(),quote=True)+'"></iframe>'))''')
md(r'''## 15. Run the local app when wanted
The server binds to your machine's loopback address and serializes bounded experiment requests. It can generate new synthetic cases. Historical CSV experiments use the CLI, then `serve --results outputs/finance/results.json`.

Leave the flag false for a clean notebook run. If you start it, stop it with `local_server.shutdown(); local_server.server_close()` or restart the kernel. The server is an educational local tool, not a production deployment.''')
defs('server','make_server')
code(r'''START_LOCAL_APP=False
if START_LOCAL_APP:
    local_server=make_server(bundle,8768)
    server_thread=threading.Thread(target=local_server.serve_forever,daemon=True)
    server_thread.start();print("Open http://127.0.0.1:8768")
else:print("Local server is off; all notebook experiments are complete.")''')
md(r'''## 16. Check parity and continue with the focused lessons
The definitions above are generated from the tested source modules, removing package-relative imports so they can run in one namespace. When the package is available, compare outputs to it. The standalone validator hides any installed package to verify that the notebook genuinely contains its dependencies.

The 22 focused lessons deepen each topic through executable examples, predictions and exercises. Keep tuning data separate from final evaluation, record failures as well as successes, and change one assumption at a time.''')
code(r'''import importlib.util
if importlib.util.find_spec("stochastic_opt"):
    from stochastic_opt.optimization import portfolio_solution as packaged_solve
    from stochastic_opt.backtesting import walk_forward as packaged_backtest
    from stochastic_opt.applications.procurement import Procurement as PackagedProcurement
    assert information == PackagedProcurement().references([40,80,140],[.25,.5,.25])
    assert np.allclose(packaged_solve(scenario_returns,"min_cvar",alpha=.8)["weights"],allocation["weights"])
    repeated=packaged_backtest(original,"min_cvar",lookback=63,rebalance_every=21,scenarios=70,seed=4)
    assert np.allclose(repeated["net_returns"],before["net_returns"])
    print("Package cross-check passed.")
else:print("Standalone notebook: no package import was needed.")
assert len(bundle["cases"])==4
print("Build complete: modeling → simulation → risk → decisions → validation → four applications.")''')
md(r'''## Reference and scope notes
The CVaR scenario formulation follows [Rockafellar and Uryasev's research](https://uryasev.github.io/publications/); linear programming uses [SciPy HiGHS](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html). The implementation is original educational code.

The continuous solver covers polyhedral constraints and convex piecewise-affine scenario costs, including the worked two-stage recourse value function. It does not implement general multistage scenario trees, distributionally robust ambiguity sets, continuous-time trading, queueing latency, derivative pricing or a proof of population chance feasibility. Covariance estimates, tail models, transaction costs and data provenance remain assumptions to investigate. The synthetic comparison is not an investment recommendation.''')
save(ROOT/'Build_Stochastic_Opt_Step_by_Step.ipynb',cells)
print('Main notebook:',sum(c['cell_type']=='code' for c in cells),'code cells,',sum(c['cell_type']=='markdown' for c in cells),'explanations')

# Focused lessons use the public package and provide independent runnable experiments.
SETUP=r'''from pathlib import Path
import sys, io
if (Path.cwd().parent/"stochastic_opt").is_dir():sys.path.insert(0,str(Path.cwd().parent))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, SVG
from stochastic_opt.distributions import sample_distribution
from stochastic_opt.processes import brownian_paths,gbm_paths,ou_paths,euler_maruyama,calibrate_gbm
from stochastic_opt.simulation import monte_carlo_mean,wilson_interval,block_bootstrap,return_scenarios,paired_difference
from stochastic_opt.risk import var_cvar,loss_summary,exponential_certainty_equivalent
from stochastic_opt.optimization import select_decision,portfolio_solution,simplex_grid,DecisionError,InfeasibleDecision,PORTFOLIO_METHODS
from stochastic_opt.backtesting import walk_forward,rebalance_fraction
from stochastic_opt.evaluation import performance,stress_portfolio
from stochastic_opt.applications.finance import synthetic_history,finance_experiment
from stochastic_opt.applications.operations import inventory_losses,inventory_critical_fractile,operations_experiment,project_completion

def show(fig):
    stream=io.StringIO();fig.savefig(stream,format="svg",bbox_inches="tight");display(SVG(data=stream.getvalue()));plt.close(fig)
'''
LESSONS=[
('probability_sampling','Probability and sampling','How does a distributional assumption change simulated outcomes?',
'Compare finite-variance normal samples with a heavy-tailed Student-t sample. A mean and a percentile summarize different features; tail estimates fluctuate.',
r'''normal=sample_distribution('normal',5000,7)
heavy=sample_distribution('student_t',5000,7,df=3)
for label,x in [('normal',normal),('Student-t',heavy)]:print(label,monte_carlo_mean(x),np.quantile(x,[.01,.99]))
fig,ax=plt.subplots();ax.hist(normal,bins=80,density=True,alpha=.5,label='normal');ax.hist(heavy,bins=80,density=True,alpha=.5,label='t(3)');ax.set_xlim(-8,8);ax.legend();show(fig)''',
r'''assert np.array_equal(sample_distribution('normal',10,7),sample_distribution('normal',10,7))
assert np.all(sample_distribution('lognormal',100,7)>0)
print('Local seeds reproduce samples; distribution choice remains a modeling assumption.')''','Change t degrees of freedom to 1. Why is a variance-based confidence interval questionable?'),
('brownian_motion','Random walks and Brownian motion','Why are increments scaled by the square root of time?',
'Brownian increments have variance dt; the terminal variance over horizon T is T. Changing the grid should not change that target variance.',
r'''records=[]
for steps in [10,50,200]:
    x=brownian_paths(5000,steps,1/steps,seed=8)
    records.append((steps,float(x[:,-1].mean()),float(x[:,-1].var())))
print(records)''',
r'''x=brownian_paths(20,100,.01,seed=2)
fig,ax=plt.subplots();ax.plot(np.linspace(0,1,101),x.T,alpha=.6);ax.set(xlabel='Time',ylabel='W(t)');show(fig)
assert np.all(x[:,0]==0)''','Replace sqrt(dt) with dt in a scratch implementation and explain the variance error.'),
('gbm_mean_reversion','GBM and mean reversion','Which process matches growth, and which pulls toward a level?',
'GBM stays positive and has multiplicative shocks. OU has additive Gaussian shocks and can cross zero; its mean reverts at a specified speed.',
r'''gbm=gbm_paths([100],[.06],[[.04]],paths=2000,steps=50,dt=.02,seed=2)
ou=ou_paths(2,1,theta=1,sigma=.2,paths=2000,steps=50,dt=.02,seed=2)
print('GBM mean, target:',gbm[:,-1,0].mean(),100*np.exp(.06))
print('OU mean, target:',ou[:,-1].mean(),1+np.exp(-1))''',
r'''fig,axes=plt.subplots(1,2,figsize=(9,3));axes[0].plot(gbm[:12,:,0].T);axes[1].plot(ou[:12].T);axes[0].set_title('GBM');axes[1].set_title('OU');show(fig)
assert np.all(gbm>0)''','Increase the horizon. Compare uncertainty growth in GBM and OU.'),
('stochastic_differential_equations','SDEs and Euler–Maruyama','How does a discretized model differ from exact transitions?',
'Euler–Maruyama uses local drift and diffusion increments. It can become negative even when the exact GBM solution is positive. Compare matched terminal expectations, not individual paths from unmatched random streams.',
r'''for steps in [4,20,100]:
    x=euler_maruyama(lambda t,x:.3*x,lambda t,x:.8*x,paths=5000,steps=steps,dt=1/steps,seed=6)
    print(steps,'mean',x[:,-1].mean(),'negative fraction',(x[:,-1]<0).mean())
print('Exact GBM expectation:',np.exp(.3))''',
r'''deterministic=euler_maruyama(lambda t,x:np.ones_like(x),lambda t,x:0*x,initial=0,paths=2,steps=10,dt=.1)
assert np.allclose(deterministic[:,-1],1)
print('Deterministic drift sanity check passed.')''','Implement a coupled Brownian grid to investigate strong error as well as mean error.'),
('monte_carlo','Monte Carlo estimation','What does adding scenarios buy us?',
'IID mean standard error scales as 1/sqrt(N). Pair decisions on the same scenarios when estimating a difference. Simulation precision does not eliminate model bias.',
r'''for n in [100,1000,10000]:
    samples=sample_distribution('normal',n,9,loc=5,scale=2)
    print(n,monte_carlo_mean(samples))''',
r'''x=sample_distribution('normal',1000,5)
a=(x-1)**2;b=(x-1.1)**2
print(paired_difference(a,b))
assert len(wilson_interval(0,100))==2''','Measure empirical coverage over many independent replications instead of checking one interval.'),
('scenarios_bootstrap','Correlation, bootstrap and scenarios','What breaks if assets are sampled independently?',
'Whole-row sampling preserves cross-asset dependence. Moving blocks preserve short local sequences within blocks; they do not model arbitrary regime changes.',
r'''h=synthetic_history(180,4)
train=h['returns'][:100]
a=return_scenarios(train,500,21,5,'bootstrap');b=return_scenarios(train,500,21,5,'gbm')
print('Historical correlation:\n',np.corrcoef(train,rowvar=False))
print('Bootstrap horizon correlation:\n',np.corrcoef(a,rowvar=False))
print('GBM horizon correlation:\n',np.corrcoef(b,rowvar=False))''',
r'''constant=np.tile([.01,.02],(20,1))
assert np.allclose(block_bootstrap(constant,5,3,5),(1+np.array([.01,.02]))**3-1)
print('Simple returns compound multiplicatively.')''','Vary block size and horizon, then compare tail losses using the same portfolio.'),
('risk_measures','Variance, VaR and CVaR','Why is a tail quantile not the same as a tail average?',
'Losses use larger-is-worse sign convention. Discrete CVaR includes fractional probability at the quantile boundary; simply averaging losses above a quantile is generally incorrect.',
r'''for alpha in [.5,.6,.9,.99]:print(alpha,var_cvar([0,1,2,3],alpha))
print(var_cvar([0,10],.9,[.95,.05]))''',
r'''assert np.isclose(var_cvar([0,1,2,3],.6)['cvar'],2.625)
assert var_cvar([-3,-2],.5)['cvar']==-2
print('Tail mass and negative-loss checks passed.')''','Construct a tied-loss example where averaging all values >= VaR gives the wrong CVaR.'),
('utility_risk_aversion','Utility and risk aversion','When is a higher expected cost a rational choice?',
'Exponential loss certainty-equivalent tends toward expected loss as aversion tends to zero. Expected log utility for portfolio wealth is a different preference with a different scale.',
r'''loss=np.array([[0,20],[8,8]])
for aversion in [0,.01,.05,.2]:
    print(aversion,[exponential_certainty_equivalent(row,aversion) for row in loss])''',
r'''decision=select_decision(loss,'utility',risk_aversion=.2)
print(decision)
assert decision['index']==1''','Change units from dollars to thousands of dollars. How should the aversion parameter change?'),
('decision_theory','Decision theory and minimax regret','Can two cautious decision rules disagree?',
'Minimax minimizes the largest loss. Minimax regret compares each outcome to the best action that could have been chosen with hindsight. Hindsight is a benchmark, not information available at decision time.',
r'''loss=np.array([[0,10],[6,6],[9,0]])
for method in ['mean','worst','minimax_regret']:
    print(method,select_decision(loss,method))
print('Regret matrix:\n',loss-loss.min(axis=0))''',
r'''weighted=select_decision(loss,'mean',weights=[.9,.1]);print(weighted)
assert weighted['index']==0''','Find a matrix where minimax and minimax regret choose different actions.'),
('stochastic_programming','Sample-average approximation','How does a first-stage decision depend on its scenario sample?',
'Choose an inventory order before demand is observed; realized sales, salvage and shortage form closed-form recourse costs. SAA minimizes the sampled mean over a finite action grid.',
r'''orders=np.arange(20,181,5);test=np.random.default_rng(999).lognormal(np.log(80)-.5*.35**2,.35,5000)
records=[]
for seed in range(5):
    demand=np.random.default_rng(seed).lognormal(np.log(80)-.5*.35**2,.35,100)
    result=select_decision(inventory_losses(orders,demand))
    q=orders[result['index']];records.append((seed,int(q),float(inventory_losses([q],test).mean())))
print(records)''',
r'''print('Analytic critical fractile:',inventory_critical_fractile())
assert np.isclose(inventory_critical_fractile(),.7)''','Increase training sample size, keeping the independent test sample fixed. Track decision stability.'),
('robust_optimization','Scenario robust optimization','What exactly is covered by a worst-case decision?',
'This implementation protects against the largest supplied scenario loss. It does not construct a distributional ambiguity set or cover unbounded possible outcomes.',
r'''loss=np.array([[0,3,40],[8,8,8],[4,7,20]])
for method in ['mean','cvar','worst']:print(method,select_decision(loss,method,alpha=.8))''',
r'''r=np.array([[.1,-.1],[-.1,.1]])
robust=portfolio_solution(r,'robust');print(robust)
assert np.allclose(robust['weights'],[.5,.5])''','Add one extreme scenario and explain why scenario minimax may change sharply.'),
('chance_constraints','Empirical chance constraints','Does satisfying a sample constraint guarantee future reliability?',
'A finite action is feasible if its training event rate is below epsilon. Independent testing and a binomial interval reveal sampling uncertainty; neither covers model misspecification.',
r'''case=operations_experiment('capacity',seed=4,train_size=100,test_size=3000)
for row in case['rows']:
    if row['criterion']=='chance':print(row)''',
r'''print('No failures in 100 tests still allows:',wilson_interval(0,100))
try:select_decision([[1,1],[2,2]],'chance',threshold=0,epsilon=.1)
except InfeasibleDecision as error:print('Explicit infeasibility:',error)''','Repeat over training seeds and measure how often the held-out event rate exceeds the training limit.'),
('simulation_optimization','Simulation-based optimization','How can shared random scenarios improve comparisons?',
'Evaluate all actions against common random numbers, then select on training outcomes only. Compare paired losses on a separate test sample. This is simulation-based finite search, not a gradient algorithm.',
r'''rng=np.random.default_rng(4);demand=rng.poisson(80,200);orders=np.arange(40,121,2)
loss=inventory_losses(orders,demand);choice=select_decision(loss,'mean');print('Selected order:',orders[choice['index']])
held=np.random.default_rng(5).poisson(80,2000)
a=inventory_losses([orders[choice['index']]],held)[0];b=inventory_losses([80],held)[0]
print(paired_difference(a,b))''',
r'''assert loss.shape==(len(orders),200)
assert choice['scope'].startswith('optimal over')''','Compare coarse and fine action grids without changing the test scenarios.'),
('walk_forward','Backtesting and walk-forward validation','Which observations may a decision use?',
'At test index t, training ends at t exclusive. Costs are paid before that return and holdings drift until the next rebalance. Do not randomly shuffle temporal data into train and test sets.',
r'''h=synthetic_history(150,2)
result=walk_forward(h['returns'],'min_cvar',lookback=63,rebalance_every=21,scenarios=80)
for row in result['rebalances']:print(row['train_start'],row['train_end_exclusive'],row['test_index'],row['weights'])''',
r'''assert all(r['train_end_exclusive']==r['test_index'] for r in result['rebalances'])
entry=rebalance_fraction([0,0],[.5,.5],.01)
assert np.isclose(entry['invested_fraction'],1/1.01)
print('Chronology and cash-entry cost checks passed.')''','Perturb returns after one test date and assert that earlier weights remain unchanged.'),
('stress_sensitivity','Stress testing and sensitivity','Which assumptions drive the result?',
'Vary a model or decision parameter while preserving the data and seed. A hypothetical stress shock has no probability unless you explicitly assign one.',
r'''h=synthetic_history(150,3)
for cost in [0,.001,.005]:
    result=walk_forward(h['returns'],'equal_weight',lookback=63,scenarios=80,cost_rate=cost)
    print(cost,result['performance']['total_return'],result['total_fees'])''',
r'''print(stress_portfolio([.5,.3,.2],[[-.2,-.05,-.1],[.03,-.15,.01]],['Broad decline','Rate-sensitive shock']))''','Separate sensitivity to cost assumptions from sensitivity to the return-generating model.'),
('financial_models','Financial market modeling','What is calibrated, and what is assumed?',
'Fit log-return mean and covariance on past data. Convert log drift to arithmetic GBM drift with the variance correction. Synthetic assets and dates are illustrative.',
r'''h=synthetic_history(180,7);train=h['returns'][:100]
model=calibrate_gbm(train,shrinkage=.1)
print(model)
assert np.allclose(model['drift']-.5*np.diag(model['covariance']),np.log1p(train).mean(axis=0)*252)''',
r'''print(h['provenance'])
print('First training date:',h['dates'][0],'last:',h['dates'][99])
print('Never fit on the later rows before evaluating the first decision.')''','Compare shrinkage 0 and 1. What covariance information is lost at 1?'),
('portfolio_optimization','Risk-aware portfolio optimization','How do objectives change weights?',
'Compare ten methods using the same horizon scenarios. Numerical methods and finite-grid chance search report their own scope of optimality; they are not interchangeable guarantees.',
r'''h=synthetic_history(160,4);r=return_scenarios(h['returns'][:100],200,21,seed=3)
solutions=[]
for method in PORTFOLIO_METHODS:
    try:
        result=portfolio_solution(r,method,loss_threshold=.1,epsilon=.2);solutions.append(result)
        print(method,np.round(result['weights'],3),result['status'])
    except DecisionError as e:print(method,e.status,e)''',
r'''for result in solutions:assert np.isclose(sum(result['weights']),1)
print('Long-only fully-invested constraints verified.')''','Add a return target or CVaR ceiling, then test how explicit infeasibility is reported.'),
('portfolio_backtesting','Portfolio backtesting and comparison','Does a fitted allocation remain good on unseen returns?',
'Compare the same chronological test period. Report net returns, drawdown, variability and trading fees, not only a favorable final score. Short samples can give unstable annualized metrics.',
r'''case=finance_experiment(synthetic_history(180,7),lookback=63,scenarios=100)
for r in case['backtests']:
    if r['status']=='completed':print(r['method'],r['performance']['total_return'],r['performance']['max_drawdown'])
fig,ax=plt.subplots()
for r in case['backtests']:
    if r['status']=='completed':ax.plot(r['performance']['equity'],label=r['method'])
ax.legend();ax.set_title('Synthetic unseen-period wealth');show(fig)''',
r'''assert all(r['performance']['equity'][0]==1 for r in case['backtests'] if r['status']=='completed')
print('Initial wealth retained for first-period fee and drawdown accounting.')''','Compare all methods over multiple synthetic seeds without selecting the winner on the test period.'),
('financial_stress','Financial stress testing','How does a decision respond outside its fitted distribution?',
'Apply hypothetical shocks to frozen initial-window weights. A stress result is distinct from a historical backtest and from a probability-weighted forecast.',
r'''case=finance_experiment(synthetic_history(140,7),lookback=63,scenarios=80)
for method,rows in case['stress'].items():print(method,rows)''',
r'''chosen=next(r for r in case['portfolios'] if r['method']=='min_cvar')
shock=stress_portfolio(chosen['weights'],[[-.4,-.1,-.25]],['Severe joint loss'])
print(shock)
assert shock[0]['portfolio_return']<0''','Design a shock that reverses the ranking of two allocations; explain which exposure caused it.'),
('inventory','Inventory decisions under demand uncertainty','How does shortage aversion change the order?',
'Order once before demand is realized. The newsvendor critical fractile anchors the unconstrained expected-profit decision; discrete grids and estimated demand introduce approximation.',
r'''case=operations_experiment('inventory',seed=7,train_size=300,test_size=3000)
for r in case['rows']:
    if r['status']=='selected':print(r['criterion'],r['action'],r['test_risk']['mean'],r['event_probability'])''',
r'''q=.7
analytic=np.exp(np.log(80)-.5*.35**2+.35*__import__('scipy').stats.norm.ppf(q))
print('Lognormal analytic expected-profit order:',analytic)
assert np.isclose(inventory_critical_fractile(),q)''','Change salvage and shortage costs; predict the critical-fractile direction before running.'),
('project_scheduling','Stochastic project scheduling','How do parallel uncertain tasks affect the finish date?',
'Simulate a dependency DAG and choose acceleration actions. The critical path can change between scenarios. This case models precedence and duration risk, not resource-constrained job-shop scheduling.',
r'''parents=[[],[0],[0],[1,2]]
assert np.allclose(project_completion([[2,3,5,1],[1,6,2,3]],parents),[8,10])
case=operations_experiment('scheduling',seed=8,train_size=300,test_size=3000)
for r in case['rows']:
    if r['status']=='selected':print(r['criterion'],r['action'],'late probability',r['event_probability'])''',
r'''try:project_completion([[1,2]],[[1],[0]])
except ValueError as e:print('Cycle rejected:',e)''','Increase the lateness penalty, then examine whether it changes the chosen acceleration.'),
('server_capacity','Server capacity planning','How much capacity buys a desired reliability level?',
'Choose an integer server count for a planning interval. Demand is a mixture with burst events; overflow is penalized. This does not simulate queue length or response-time percentiles.',
r'''case=operations_experiment('capacity',seed=9,train_size=300,test_size=3000)
for r in case['rows']:
    if r['status']=='selected':print(r['criterion'],r['action'],'mean cost',r['test_risk']['mean'],'overload',r['event_probability'])''',
r'''chance=next(r for r in case['rows'] if r['criterion']=='chance')
print('Held-out interval:',chance.get('event_interval'))
assert case['test_size']==3000''','Change burst frequency and evaluate a policy fitted to the old distribution without refitting it.')
]
assert len(LESSONS)==22
index=['# Focused notebook curriculum','', 'For a first pass, work through **09 → 07 → 20 → 10 → 12 → 17 → 18**. This sequence takes one decision from expected cost to tail risk, recourse, sampling uncertainty, feasibility and portfolio accounting. Lessons 01–06 develop the probability and process background. The remaining lessons explore alternative models and objectives. Each exercise has an executable solution.', '', 'Install the project with `python -m pip install -e ".[learn]"`. Each lesson can run independently; the master notebook contains the source definitions inline.','']
for i,(slug,title,question,concept,experiment,check,exercise) in enumerate(LESSONS,1):
    cells=[]
    md(f'# {i:02}. {title}\n\n**Question:** {question}\n\nThis lesson uses the tested package. Read the master build-along notebook to construct the implementation itself.')
    code(SETUP)
    md('## Model and assumptions\n\n'+concept)
    code(experiment)
    md('## Check the contract\n\nUse a concrete invariant to distinguish a plausible output from a correct implementation.')
    code(check)
    for explanation, calculation in WORKSHOPS.get(i, []):
        md(explanation)
        code(calculation)
    md('## Exercise\n\n'+exercise)
    reasoning, solution=SOLUTIONS[i]
    md('### Worked solution\n\n'+reasoning)
    code(solution)
    filename=f'{i:02}_{slug}.ipynb';save(ROOT/'notebooks'/filename,cells)
    index.append(f'{i}. [{title}]({filename}) — {question}')
(ROOT/'notebooks/README.md').write_text('\n'.join(index)+'\n')
print('Created 22 focused lessons with worked solutions.')
