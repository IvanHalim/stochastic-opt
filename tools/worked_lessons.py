"""Worked sections and exercise solutions for the focused notebook generator."""
# Each section pairs the reasoning with code a reader can change and run.
WORKSHOPS = {
7: [(r"""### Account for every unit of tail probability

Suppose the three distinct losses are 0, 4 and 12, with probabilities .70, .25 and .05.
At 90% confidence the first two atoms bring the CDF to .95. The smallest loss with CDF at
least .90 is therefore 4. Of the .10 tail, .05 comes from loss 12 and the other .05 comes
from loss 4. The tail average is $(.05\cdot12+.05\cdot4)/.10=8$.
Compare this calculation with minimizing $F(\eta)=\eta+\sum_s p_s(L_s-\eta)^+/(1-\alpha)$.
Its slope between atoms is $1-P(L>\eta)/(1-\alpha)$, so its minimum occurs where the CDF
crosses the confidence level. Exact boundary equality can give a whole interval of minimizers.""",
"""loss = np.array([0.,4.,12.])
p = np.array([.70,.25,.05])
alpha = .90
etas = np.linspace(-2,14,129)
F = etas + np.maximum(loss[None,:]-etas[:,None],0) @ p / (1-alpha)
risk = var_cvar(loss,alpha,p)
print('CDF',p.cumsum(),'VaR',risk['var'],'CVaR',risk['cvar'])
assert np.isclose(F.min(),8) and np.isclose(risk['cvar'],8)
fig,ax=plt.subplots(figsize=(6,3))
ax.plot(etas,F); ax.scatter([4],[8],color='crimson')
ax.set(xlabel='Candidate threshold η',ylabel='Tail objective F(η)'); show(fig)""")],
9: [(r"""### Price the decision before observing the outcome

The expected loss of a fixed action is $\sum_s p_s L(a,s)$. Taking the minimum after
summing enforces one decision across all scenarios. Swapping the order lets the decision
depend on the outcome. With probabilities .9 and .1, the first row above costs 1 on
average. A policy that sees the column before acting can obtain zero in each column.
Their difference measures the value of that information on this finite problem.""",
"""p=np.array([.9,.1])
weighted_terms=loss*p
print('Contributions by outcome',weighted_terms,'row totals',weighted_terms.sum(axis=1),sep='\\n')
before=np.min(weighted_terms.sum(axis=1))
after=p@np.min(loss,axis=0)
assert before==1 and after==0
assert before==select_decision(loss,'mean',weights=p)['objective']""")],
10: [(r"""### From an estimated cost to a decision

For training outcomes $D_1,\ldots,D_N$, SAA replaces $E[L(q,D)]$ by
$\hat f_N(q)=N^{-1}\sum_i L(q,D_i)$. For a fixed $q$ this is an unbiased estimate
under IID sampling. Choosing the minimum exploits sampling noise:
$E[\min_q \hat f_N(q)]\leq\min_q E[\hat f_N(q)]$. An independent evaluation sample
estimates the performance of the chosen order conditional on that fit. An individual
training-to-test gap can have either sign.

Here the continuous procurement decision includes emergency supply. Each replication
gets its own training and evaluation streams. Larger training counts extend the same
training sample, and every policy in that replication faces the same test demand.""",
"""from stochastic_opt.study import procurement_study, summarize_study
settings=dict(seed=25,replications=8,scenario_counts=[16,64,256],evaluation_size=1200,
              alpha=.95,risk_aversion=.5,service_epsilon=.10)
runs=procurement_study(**settings)
groups=summarize_study(runs)
matched=[g for g in groups if g['training_model']==g['evaluation_model']=='burst'
         and g['policy']=='mean_saa']
for g in matched:
    print(g['train_size'],'order SD',round(g['order_sd'],2),'test minus train cost',
          round(g['objective_gap'],2),'paired cost minus EV',np.round(g['mean_minus_ev_interval95'],2))
fig,axes=plt.subplots(1,2,figsize=(9,3))
for rep in range(settings['replications']):
    rows=[r for r in runs if r['replication']==rep and r['training_model']==r['evaluation_model']=='burst'
          and r['policy']=='mean_saa']
    ns=[r['train_size'] for r in rows]
    axes[0].plot(ns,[r['order'] for r in rows],marker='.',alpha=.65)
    axes[1].plot(ns,[r['objective_gap'] for r in rows],marker='.',alpha=.65)
axes[0].set(xlabel='Training scenarios',ylabel='Advance order (units)')
axes[1].set(xlabel='Training scenarios',ylabel='Held-out minus fitted cost')
axes[1].axhline(0,color='black',lw=.7); fig.tight_layout(); show(fig)""")],
12: [(r"""### Convert the service constraint to a lower bound

With regular order $q$ and emergency capacity $K$, incomplete service occurs exactly when
$D>q+K$. Hence $P(D>q+K)\leq\epsilon$ is equivalent to
$q\geq \operatorname{VaR}_{1-\epsilon}(D)-K$. Equality at the boundary counts as served.
For demand 0, 90, 150 with masses .80, .15, .05, the .90 quantile is 90. If $K=10$ the
smallest permitted order is 80. Tightening the target to 1% would require 140 units
and the 90-unit regular supplier cannot deliver them.""",
"""from stochastic_opt.applications.procurement import Procurement
supplier=Procurement(order_cap=90,emergency_cap=10)
d=[0,90,150]; p=[.8,.15,.05]
fit=supplier.solve(d,p,service_epsilon=.10)
flows=supplier.recourse(fit['order'],d)
print('Order',fit['order'],'unserved',flows['unserved'],'LP diagnostics',fit['diagnostics'])
assert fit['order']==80 and np.isclose(p @ flows['service_failure'],.05)
try:
    supplier.solve(d,p,service_epsilon=.01)
except InfeasibleDecision as error:
    print(error.status,str(error))
else:
    raise AssertionError('The supplier cap makes this target infeasible')""")],
17: [(r"""### Which feasible portfolios have zero variance?

For scenario returns $R$, zero variance means $(R_s-R_1)^Tw=0$ for every
positive-probability scenario, in addition to the budget, cap and return constraints.
Maximize excess return on that intersection to look for a constant, positive payoff.

Write $b$ for the fraction held in the risky second asset below. The expected return
is .01 at every allocation, and the two outcomes deviate from it by $\pm .03b$.
With a .6 cap on both assets, $.4\leq b\leq .6$, so the largest finite Sharpe is
$.01/(.03\cdot.4)=5/6$. Removing the cap admits $b=0$. A constant positive payoff
has no finite Sharpe value. The solver returns its weights in a typed exception.""",
"""from stochastic_opt.optimization import PositiveExcessZeroVariance
returns=np.array([[.01,.04],[.01,-.02]])
finite=portfolio_solution(returns,'max_sharpe',cap=.6)
print(finite['weights'],finite['sharpe_ratio'],finite['diagnostics'])
assert np.allclose(finite['weights'],[.6,.4]) and np.isclose(finite['sharpe_ratio'],5/6)
try:
    portfolio_solution(returns,'max_sharpe')
except PositiveExcessZeroVariance as error:
    print(error.status,error.diagnostics)
    assert np.ptp(returns@error.diagnostics['weights'])==0
else:
    raise AssertionError('The riskless witness should be reported')""")],
18: [(r"""### Match each prediction to what the portfolio could earn

The loss forecast is for one whole rebalance interval before trading fees. To score it,
compound each asset's daily returns over that interval and apply its initial portfolio
weight. Rebalancing inside this calculation would create another strategy. For wealth
accounting use the daily net series, which also includes fees. A short final interval
contributes to wealth but cannot score a full-horizon forecast.

A precisely minimized scenario CVaR is a statement about the supplied sample. Forecast
errors measure how that sample represented later returns. Net wealth also depends on the
order of returns, drift and the price of rebalancing.""",
"""row=next(r for r in case['backtests'] if r['method']=='min_cvar')
forecast=row['horizon_forecasts'][0]
t=forecast['test_index']; h=case['rebalance_every']
actual=np.prod(1+np.asarray(case['returns'])[t:t+h],axis=0)-1
assert np.isclose(forecast['realized_gross_loss'],-actual @ row['rebalances'][0]['weights'])
print('Mean forecast, VaR, realized gross loss',*[round(forecast[k],5) for k in
      ['expected_loss','var','realized_gross_loss']])
print('Two-sided traded notional / pretrade wealth, summed across trades',
      round(row['total_traded_fraction'],4),'fees / initial wealth',round(row['total_fees'],4))""")],
20: [(r"""### Add a second supplier and solve for one advance order

The regular supplier charges 3 per unit, up to 140. After observing this period's demand
$d_s$, expedite $e_s\leq20$ units at 6 each, record unmet units $u_s$ at a penalty of 12,
and return surplus $v_s$ for a credit of 1. The balance in each scenario is
$q+e_s+u_s=d_s+v_s$. All variables are nonnegative. There is one $q$ in all balances.
A reader can reconstruct the extensive-form LP by making one column for $q$ and three
more columns for each scenario.

Because emergency units cost less than the penalty, dispatch them first. For fixed $q$
this gives $e=\min(20,(d-q)^+)$, $u=(d-q-20)^+$ and $v=(q-d)^+$.
Substitution gives the maximum of three affine functions of $q$:
$2q+d$, $-3q+6d$, and $-9q+12d-120$. The shared solver puts an upper envelope over
those pieces with one epigraph variable per scenario. Plot the envelope and its weighted mean.""",
"""from stochastic_opt.applications.procurement import Procurement
supplier=Procurement()
d=np.array([40.,80.,140.]); p=np.array([.25,.50,.25])
orders=np.linspace(0,140,141)
costs=np.array([supplier.recourse(q,d)['cost'] for q in orders])
fig,ax=plt.subplots(figsize=(7,3))
ax.plot(orders,costs,alpha=.5); ax.plot(orders,costs@p,color='black',lw=2,label='Expected cost')
answer=supplier.solve(d,p); ax.scatter(answer['order'],answer['objective'],color='crimson',zorder=3)
ax.set(xlabel='Advance order q (units)',ylabel='Cost per period'); ax.legend(); show(fig)
dispatch=supplier.recourse(answer['order'],d)
print('Columns: demand, expedited, unmet, surplus, cost')
print(np.column_stack([d]+[dispatch[k] for k in ['expedited','unserved','surplus','cost']]))
assert np.allclose(dispatch['cost'],[280,320,480])
assert np.isclose(p @ dispatch['cost'],350) and answer['order']==120"""),
(r"""### Give the planner information at three different times

An expected-value planner replaces demand by its weighted mean, 85. Evaluate that single
order against all three outcomes to obtain EEV. The stochastic planner chooses one order
against the entire distribution, giving RP. A clairvoyant planner could order separately
for each future demand, giving WS. In this cost-minimizing model $WS\leq RP\leq EEV$.
The first inequality follows from relaxing the shared-order constraint. The second
follows because the expected-value order is feasible. These inequalities compare values
on one law. A fresh holdout can reverse the ranking of two trained policies.""",
"""ref=supplier.references(d,p)
print(ref)
assert ref['expected_result_of_ev']==376.25 and ref['recourse_problem']==350
assert ref['wait_and_see']==255 and ref['vss']==26.25 and ref['evpi']==95
for lam in [0,.25,1.]:
    sol=supplier.solve(d,p,criterion='mean_cvar',risk_aversion=lam,alpha=.8)
    print('λ, order, mean cost, CVaR',lam,sol['order'],sol['risk']['mean'],sol['risk']['cvar'])
    assert np.isclose(sol['objective'],sol['risk']['mean']+lam*sol['risk']['cvar'])
try:
    supplier.recourse(d,d)
except ValueError as error:
    print('Giving each scenario its own advance order:',error)
else:
    raise AssertionError('Dispatch must accept one common order')""")],
}

SOLUTIONS = {
1: ("At one degree of freedom the t law is Cauchy. The sample mean itself has a Cauchy distribution at every sample size. Its population variance and the usual mean standard error are undefined. Compare the middle and largest observations across fresh draws.",
"""from scipy.stats import t
assert np.isnan(t.stats(1,moments='v'))
for seed in range(3):
    x=sample_distribution('student_t',1000,seed,df=1)
    print(seed,np.median(x),x.mean(),np.max(np.abs(x)))"""),
2: ("Using increments of size dt gives terminal variance N·dt². At fixed horizon one, this is 1/N. Reuse identical shocks to isolate the scaling error.",
"""z=np.random.default_rng(3).normal(size=(4000,100))
correct=(.1*z).sum(axis=1); wrong=(.01*z).sum(axis=1)
print(correct.var(),wrong.var())
assert np.isclose(wrong.var()/correct.var(),.01)"""),
3: ("The OU variance tends to σ²/(2θ). For GBM the variance of log price grows as σ²T. The comparable quantities below are OU level variance and GBM log-price variance.",
"""for horizon in [1,4,12]:
    terminal=ou_paths(2,1,theta=1,sigma=.2,paths=5000,steps=1,dt=horizon,seed=7)[:,-1]
    print(horizon,terminal.var(),.02*(-np.expm1(-2*horizon)),.04*horizon)
    assert abs(terminal.var()-.02*(-np.expm1(-2*horizon)))<.002"""),
4: ("Sum fine Brownian increments into coarse blocks. Both discretizations then see exactly the same terminal Brownian shock. Mean absolute terminal error measures pathwise accuracy.",
"""fine=np.random.default_rng(5).normal(0,1/np.sqrt(128),(3000,128))
exact=np.exp((.3-.5*.8**2)+.8*fine.sum(axis=1))
for steps in [4,16,128]:
    dw=fine.reshape(len(fine),steps,-1).sum(axis=2)
    euler=np.prod(1+.3/steps+.8*dw,axis=1)
    print(steps,'mean absolute error',np.abs(euler-exact).mean())"""),
5: ("Treat an entire independent sample as one coverage trial. For normal draws the Student-t interval has its stated coverage under the model. The observed fraction itself has binomial uncertainty.",
"""rng=np.random.default_rng(32)
hits=0
for _ in range(200):
    lo,hi=monte_carlo_mean(rng.normal(5,2,20))['interval']
    hits+=int(lo<=5<=hi)
print(hits,'of 200 cover 5, Wilson interval',wilson_interval(hits,200))"""),
6: ("Freeze an allocation and horizon. Compare changing block length first, then horizon. Longer blocks retain longer observed sequences while admitting fewer distinct starting positions. Tail-loss differences also contain Monte Carlo error.",
"""w=np.full(train.shape[1],1/train.shape[1])
for horizon in [1,5,21]:
    for length in [1,5,10]:
        scenarios=block_bootstrap(train,1000,horizon,length,seed=12)
        print(horizon,length,round(var_cvar(-scenarios@w)['cvar'],4))
tiny=np.array([[.01],[.02],[.09]])
assert len(np.unique(block_bootstrap(tiny,200,1,3,seed=2)))==3"""),
7: ("Split the boundary atom into two named outcomes. The distribution of losses is unchanged. Conditioning on all losses at least as large as VaR includes .25 probability at the boundary. The tail requires only .05 of that atom.",
"""loss=np.array([0.,4.,4.,12.]); p=np.array([.7,.15,.1,.05])
tail=var_cvar(loss,.9,p); above=loss>=tail['var']
naive=np.average(loss[above],weights=p[above])
print('All boundary ties included',naive,'exact upper 10%',tail['cvar'])
assert np.isclose(tail['cvar'],8) and not np.isclose(naive,8)
# At the .80 boundary, .70 + .10 covers the first two outcomes.
assert var_cvar([0,1,2],.80,[.70,.10,.20])['var']==1"""),
8: ("The exponent aL must be dimensionless. Dividing numerical losses by 1,000 requires multiplying the aversion coefficient by 1,000. The certainty equivalent then converts back to the same currency amount.",
"""dollars=np.array([0.,20.]); a=.05
assert np.isclose(exponential_certainty_equivalent(dollars,a),
                  1000*exponential_certainty_equivalent(dollars/1000,1000*a))"""),
9: ("With unequal scenario minima, regret can favor an action with a larger worst absolute loss. Work the two column minima out before running the selectors.",
"""example=np.array([[0,10],[5,8]])
regret=example-example.min(axis=0)
print(regret,regret.max(axis=1))
assert select_decision(example,'worst')['index']==1
assert select_decision(example,'minimax_regret')['index']==0"""),
10: ("Read the paired study above. The dispersion of the order describes sensitivity to training draws. The interval for the cost difference uses one paired difference per replication. To isolate model error, freeze the trained order and change only the evaluation law.",
"""n=settings['scenario_counts'][-1]
pair=[r for r in runs if r['training_model']=='smooth' and r['train_size']==n
      and r['policy']=='mean_saa' and r['replication']==0]
assert len(pair)==2 and pair[0]['order']==pair[1]['order']
for r in pair: print(r['evaluation_model'],r['order'],r['test_cvar'],r['demand_quantile_error'])"""),
11: ("Adding one scenario can determine the worst cost even when it has very little probability. Compare the supported maximum to the weighted mean.",
"""old=np.array([[1,3],[4,4]])
new=np.column_stack((old,[100,4]))
assert select_decision(old,'worst')['index']==0
assert select_decision(new,'worst',weights=[.4995,.4995,.001])['index']==1
assert select_decision(new,'mean',weights=[.4995,.4995,.001])['index']==0"""),
12: ("Each training sample chooses its own service-constrained plan. Count passes on independent test samples with a Wilson interval for the replication-level pass rate. This event depends on the finite evaluation sample size.",
"""from stochastic_opt.study import draw_demand
passed=0
for rep in range(20):
    train_d=draw_demand('smooth',40,[71,rep,0]); test_d=draw_demand('burst',1000,[71,rep,1])
    fit=Procurement().solve(train_d,service_epsilon=.10)
    passed+=int(Procurement().recourse(fit['order'],test_d)['service_failure'].mean()<=.10)
print('Held-out target passes',passed,'of 20',wilson_interval(passed,20))"""),
13: ("The fine grid contains the coarse grid, so its optimal training loss can only fall. On new demand either order may win. A paired comparison retains their common demand shocks.",
"""orders2=np.arange(40,121)
coarse=orders[choice['index']]
fine_fit=select_decision(inventory_losses(orders2,demand))
fine=orders2[fine_fit['index']]
assert fine_fit['objective'] <= choice['objective']+1e-9
diff=paired_difference(*inventory_losses([fine,coarse],held))
print('Orders',fine,coarse,'paired held-out difference',diff['interval'])"""),
14: ("Change the first realized return at index 84. The weights chosen just before that observation must be identical in both histories. Later fits may change once the observation enters their windows.",
"""shift=h['returns'].copy(); shift[84:]=-.10
other=walk_forward(shift,'min_cvar',lookback=63,rebalance_every=21,scenarios=80)
for left,right in zip(result['rebalances'],other['rebalances']):
    if left['test_index']<=84:
        assert left['training_sha256']==right['training_sha256'] and np.allclose(left['weights'],right['weights'])
assert np.allclose(result['net_returns'][:21],other['net_returns'][:21])"""),
15: ("A fee change affects net accounting. The allocation rule here uses gross scenarios. Changing the scenario model can change the allocation itself. Run one factor at a time on the same history.",
"""def run(cost,model):
    return walk_forward(h['returns'],'min_cvar',lookback=63,scenarios=80,cost_rate=cost,scenario_method=model)
a,b,c=run(0,'bootstrap'),run(.005,'bootstrap'),run(0,'gbm')
assert np.allclose(a['rebalances'][0]['weights'],b['rebalances'][0]['weights'])
for row in (a,b,c):print(row['config']['cost_rate'],row['config']['scenario_method'],row['performance']['total_return'])"""),
16: ("Full diagonal shrinkage retains marginal log variances and removes all estimated cross-covariances. Predict how this affects the variance of an equally weighted portfolio.",
"""A=calibrate_gbm(train,shrinkage=0)['covariance']
B=calibrate_gbm(train,shrinkage=1)['covariance']
assert np.allclose(B,np.diag(np.diag(A)))
w=np.ones(len(A))/len(A); print('Unshrunk and diagonal variances',w@A@w,w@B@w)"""),
17: ("A target of .03 is above the largest feasible expected return in the two-asset example. A time limit would have a different status. Inspect the diagnostic before drawing an economic conclusion.",
"""try:
    portfolio_solution(returns,'max_sharpe',min_return=.03)
except InfeasibleDecision as error:
    print(error.status,error.diagnostics)
    assert np.isclose(error.diagnostics['maximum_mean_return'],.01)
else:
    raise AssertionError('An impossible target cannot produce a portfolio')"""),
18: ("Freeze all ten methods, the window and fees before generating histories. Subtract the equal-weight return on the same path. With three independent paths, inspect every difference. Combining daily returns into a large IID sample would understate temporal dependence.",
"""for seed in [7,11,19]:
    trial=finance_experiment(synthetic_history(140,seed),seed=seed,lookback=63,scenarios=70,methods=PORTFOLIO_METHODS)
    base=trial['backtests'][0]['performance']['total_return']
    print(seed,{r['method']:round(r['performance']['total_return']-base,3)
                if r['status']=='completed' else r['status'] for r in trial['backtests']})"""),
19: ("A shock proportional to the difference between two weight vectors favors the first by their squared distance times the shock size. Reversing the shock reverses the ranking.",
"""left=np.array(case['portfolios'][0]['weights']); right=np.array(chosen['weights'])
shocks=np.array([left-right,right-left])*.2
differences=shocks @ (left-right)
print('Difference in stress returns',differences)
assert differences[0]>0>differences[1]"""),
20: ("For the original inventory model, one more unsold unit costs purchase minus salvage. A missed sale costs sale plus shortage minus purchase. Increasing shortage raises the critical fractile; increasing salvage lowers the overage cost and also raises it. Both changes increase the preferred demand quantile.",
"""base=inventory_critical_fractile()
rates=[inventory_critical_fractile(shortage=5),inventory_critical_fractile(salvage=2)]
print(base,rates); assert min(rates)>base
# In the two-supplier model a cost change can leave q at the same scenario breakpoint.
print('Higher unmet-demand penalty',Procurement(penalty=16).solve(d,p)['order'])"""),
21: ("Compare expected costs at two lateness prices on identical completion samples. The acceleration premium is fixed. A policy with lower expected tardiness gains more as the price increases.",
"""from stochastic_opt.applications.operations import schedule_losses
tasks=np.array([[4,7,6,3],[5,12,10,6],[5,10,12,5]])
actions=[dict(multipliers=[1,1,1,1],cost=0),dict(multipliers=[1,.75,.75,1],cost=30)]
for price in [5,100]:
    costs,finishes=schedule_losses(actions,tasks,parents,deadline=18,late_cost=price)
    print(price,costs.mean(axis=1),select_decision(costs)['index'])
assert select_decision(costs)['index']==1"""),
22: ("Fit the service policy with a 12% burst rate, then hold its server count fixed. Use the same base load and uniform burst draws at both frequencies so increased bursts cannot decrease overload in this paired test.",
"""servers=chance['index']+1
rng=np.random.default_rng(112)
base=rng.lognormal(np.log(420)-.5*.3**2,.3,3000); u=rng.random(3000)
rates=[np.mean(base+200*(u<b)>100*servers) for b in [.12,.35]]
print(servers,'servers, observed overload rates',rates); assert rates[1]>=rates[0]"""),
}
