"""Finance is one application of the generic scenario and risk machinery."""
import csv
from datetime import date,timedelta
from pathlib import Path
import hashlib
import numpy as np
from ..validation import returns_array, positive_int
from ..processes import gbm_paths
from ..simulation import return_scenarios
from ..optimization import portfolio_solution, PORTFOLIO_METHODS, DecisionError
from ..backtesting import walk_forward
from ..evaluation import stress_portfolio


def synthetic_history(periods=504,seed=7):
    positive_int(periods,'periods',low=20,high=5000)
    volatility=np.array([.20,.08,.13])
    correlation=np.array([[1,.1,.25],[.1,1,-.05],[.25,-.05,1]])
    covariance=correlation*np.outer(volatility,volatility)
    path=gbm_paths([100]*3,[.08,.03,.055],covariance,paths=1,steps=periods,seed=seed)[0]
    returns=path[1:]/path[:-1]-1
    # A labeled, synthetic regime shock demonstrates model mismatch.
    start=periods//2
    returns[start:start+5,0]=np.expm1(np.log1p(returns[start:start+5,0])-.035)
    dates=[];day=date(2020,1,1)
    while len(dates)<periods:
        if day.weekday()<5:dates.append(day.isoformat())
        day+=timedelta(days=1)
    return dict(returns=returns,dates=dates,assets=['Growth','Defensive','Diversifier'],
                provenance=f'SYNTHETIC three-asset GBM history with an inserted regime shock; seed {seed}; weekdays are illustrative, not an exchange calendar')


def read_returns_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        reader=csv.reader(f)
        try:header=next(reader)
        except StopIteration:raise ValueError('CSV is empty')
        if len(header)<2 or header[0]!='date' or len(set(header))!=len(header) or any(not x.strip() for x in header):
            raise ValueError('CSV needs date followed by unique asset names')
        dates=[];rows=[]
        for line,row in enumerate(reader,2):
            if len(row)!=len(header):raise ValueError(f'CSV line {line}: missing/extra fields')
            try:
                parsed=date.fromisoformat(row[0])
                if parsed.isoformat()!=row[0]:raise ValueError('date must be YYYY-MM-DD')
                values=[float(x) for x in row[1:]]
            except ValueError as exc:raise ValueError(f'CSV line {line}: invalid date or return') from exc
            if dates and row[0]<=dates[-1]:raise ValueError('CSV dates must be strictly increasing and unique')
            dates.append(row[0]);rows.append(values)
    returns=returns_array(rows)
    return dict(returns=returns,dates=dates,assets=header[1:],
                provenance='User-supplied simple-return CSV; data quality, point-in-time universe and corporate-action treatment are user responsibilities')


def write_returns_csv(history,path):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['date']+history['assets'])
        writer.writerows([d]+list(r) for d,r in zip(history['dates'],history['returns']))


def finance_experiment(history=None,seed=7,lookback=126,rebalance_every=21,scenarios=300,cost_rate=.001,
                       methods=('equal_weight','min_variance','mean_variance','min_cvar'),scenario_method='bootstrap'):
    history=synthetic_history(seed=seed) if history is None else history
    returns=returns_array(history['returns'])
    if len(history['assets'])!=returns.shape[1] or len(history['dates'])!=len(returns):raise ValueError('history dimensions inconsistent')
    positive_int(lookback,'lookback',low=2,high=len(returns)-1)
    if not methods or len(set(methods))!=len(methods) or any(m not in PORTFOLIO_METHODS for m in methods):raise ValueError('invalid portfolio methods')
    # Snapshot uses the FIRST training window, not all data later called a backtest.
    snapshot=return_scenarios(returns[:lookback],scenarios,rebalance_every,seed,scenario_method)
    portfolios=[];backtests=[]
    for method in methods:
        parameters=dict(loss_threshold=.10,epsilon=.20) if method=='chance' else {}
        try:
            portfolio=portfolio_solution(snapshot,method,**parameters)
            portfolios.append(dict(portfolio,solver_status=portfolio['status'],status='selected'))
        except DecisionError as exc:
            portfolios.append(dict(method=method,status=exc.status,reason=str(exc),diagnostics=exc.diagnostics))
        try:
            result=walk_forward(returns,method,lookback,rebalance_every,scenarios,seed,scenario_method,cost_rate,parameters=parameters,dates=history['dates'])
            backtests.append(dict(status='completed',**result))
        except DecisionError as exc:
            backtests.append(dict(method=method,status=exc.status,reason=str(exc),diagnostics=exc.diagnostics))
    n=returns.shape[1]
    shocks=np.vstack((np.full(n,-.12),np.linspace(-.25,.02,n),np.linspace(.02,-.15,n)))
    stress={row['method']:stress_portfolio(row['weights'],shocks,['Broad decline','First-asset shock','Last-asset shock']) for row in portfolios if 'weights' in row}
    return dict(kind='finance',seed=seed,assets=history['assets'],provenance=history['provenance'],
                data_sha256=hashlib.sha256(returns.astype('<f8').tobytes()).hexdigest(),
                observations=len(returns),dates=history['dates'],returns=returns.tolist(),
                lookback=lookback,rebalance_every=rebalance_every,scenario_method=scenario_method,
                scenarios=scenarios,cost_rate=cost_rate,portfolios=portfolios,backtests=backtests,stress=stress,
                snapshot_note='Portfolio snapshot and stress weights are fitted only to the first lookback window. Each backtest subsequently refits on its own rolling past window. Stress shocks are hypothetical, with no assigned probabilities.')
