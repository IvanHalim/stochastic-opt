"""Chronological decisions, drifted holdings and self-financing transaction costs."""
import hashlib
import numpy as np
from scipy.optimize import brentq
from .validation import array, returns_array, positive_int, portfolio_weights
from .simulation import return_scenarios
from .optimization import portfolio_solution, PORTFOLIO_METHODS
from .evaluation import performance


def rebalance_fraction(previous, target, cost_rate):
    previous=array(previous,'previous asset weights',1)
    target=portfolio_weights(target,len(previous))
    if np.any(previous < -1e-8) or previous.sum()>1+1e-7 or not np.isfinite(cost_rate) or not 0<=cost_rate<=0.05:
        raise ValueError('previous assets must total at most one; cost rate in [0,0.05]')
    # The target is applied to wealth AFTER fees, not to fictitious pre-fee wealth.
    def balance(fraction): return fraction+cost_rate*np.abs(fraction*target-previous).sum()-1
    fraction=1.0 if cost_rate==0 else float(brentq(balance,0,1,xtol=1e-14))
    traded=float(np.abs(fraction*target-previous).sum())
    return dict(invested_fraction=fraction,fee_fraction=1-fraction,traded_fraction=traded)


def walk_forward(returns, method='min_cvar', lookback=126, rebalance_every=21, scenarios=300,
                 seed=0, scenario_method='bootstrap', cost_rate=0.001, periods_per_year=252,
                 parameters=None, dates=None):
    returns=returns_array(returns);total,n=returns.shape
    positive_int(lookback,'lookback',low=2,high=total-1)
    positive_int(rebalance_every,'rebalance frequency',high=total)
    positive_int(scenarios,'scenarios',low=2,high=5000)
    positive_int(seed,'seed',low=0,high=2**32-1)
    if method not in PORTFOLIO_METHODS:raise ValueError('unknown portfolio method')
    if scenario_method not in ('bootstrap','gbm'):raise ValueError('unknown scenario model')
    if not np.isfinite(cost_rate) or not 0<=cost_rate<=0.05:raise ValueError('cost rate must be in [0,0.05]')
    if dates is not None:
        from datetime import date
        if len(dates)!=total:raise ValueError('date count must match returns')
        if any(date.fromisoformat(d).isoformat()!=d for d in dates) or any(a>=b for a,b in zip(dates,dates[1:])):
            raise ValueError('dates must be strictly increasing unique ISO dates')
    parameters=parameters or {}
    if not isinstance(parameters,dict):raise ValueError('parameters must be a mapping')
    wealth=1.0;holdings=np.zeros(n);net=[];records=[];end_weights=[];fee_total=0.0
    for t in range(lookback,total):
        before=wealth
        if (t-lookback)%rebalance_every==0:
            training=returns[t-lookback:t]
            scenario_seed=int(np.random.SeedSequence([seed,t-lookback]).generate_state(1)[0])
            # Fixed decision horizon. Do not inspect future values or shorten it using test outcomes.
            simulated=return_scenarios(training,scenarios,rebalance_every,scenario_seed,scenario_method,periods_per_year)
            decision=portfolio_solution(simulated,method=method,**parameters)
            target=np.array(decision['weights'])
            trade=rebalance_fraction(holdings,target,cost_rate)
            fee=wealth*trade['fee_fraction'];fee_total+=fee
            wealth*=trade['invested_fraction'];holdings=target
            records.append(dict(test_index=t,train_start=t-lookback,train_end_exclusive=t,
                                scenario_seed=scenario_seed,training_sha256=hashlib.sha256(training.astype('<f8').tobytes()).hexdigest(),
                                weights=target.tolist(),fee=fee,traded_fraction=trade['traded_fraction'],
                                model=decision,decision_time='after observation t-1, before return t'))
        gross=1+float(holdings@returns[t])
        wealth*=gross
        holdings=holdings*(1+returns[t])/gross
        net.append(wealth/before-1)
        end_weights.append(holdings.tolist())
    # Score the forecast only once a complete, nonoverlapping horizon is observed.
    # Frozen positions compound asset by asset. The forecast uses gross returns.
    horizon_losses = []
    for record in records:
        t = record['test_index']
        if t + rebalance_every <= total:
            asset_returns = np.expm1(np.log1p(returns[t:t+rebalance_every]).sum(axis=0))
            loss = -float(asset_returns @ record['weights'])
            risk = record['model']['risk']
            horizon_losses.append(dict(test_index=t, realized_gross_loss=loss, expected_loss=risk['mean'],
                                       var=risk['var'], alpha=risk['alpha'], var_exceeded=bool(loss > risk['var'])))
    metrics=performance(net,periods_per_year=periods_per_year)
    return dict(method=method,net_returns=net,end_weights=end_weights,rebalances=records,
                performance=metrics,total_fees=fee_total,horizon_forecasts=horizon_losses,
                total_traded_fraction=float(sum(r['traded_fraction'] for r in records)),
                dates=list(dates[lookback:]) if dates is not None else None,
                config=dict(lookback=lookback,rebalance_every=rebalance_every,scenarios=scenarios,seed=seed,
                            scenario_method=scenario_method,cost_rate=cost_rate,periods_per_year=periods_per_year,parameters=parameters),
                limitations='Long-only, frictionless price availability with proportional trading fees. No tax, slippage, market impact or transaction-cost optimization. Static universe; input provenance determines survivorship bias.')
