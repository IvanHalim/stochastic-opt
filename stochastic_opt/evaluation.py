"""Out-of-sample evaluation and diagnostics with explicit conventions."""
import numpy as np
from .validation import array, positive_int, portfolio_weights
from .risk import loss_summary
from .simulation import paired_difference, wilson_interval


def evaluate_decision(losses, alpha=0.95, threshold=0.0):
    losses=array(losses,'held-out losses',1)
    summary=loss_summary(losses,alpha,threshold=threshold)
    summary['violation_interval_95']=wilson_interval(int(np.sum(losses>threshold)),len(losses))
    summary['interval_assumption']='independent held-out scenarios; model uncertainty excluded'
    return summary


def performance(net_returns, initial=1.0, periods_per_year=252, annual_risk_free=0.0):
    r=array(net_returns,'net returns',1)
    positive_int(periods_per_year,'periods per year')
    if np.any(r<=-1) or not np.isfinite(initial) or initial<=0 or not np.isfinite(annual_risk_free) or annual_risk_free<=-1:
        raise ValueError('returns > -1, initial wealth > 0 and annual risk-free > -1 are required')
    equity=initial*np.r_[1.0,np.cumprod(1+r)]
    if not np.all(np.isfinite(equity)):raise ValueError('wealth overflow')
    daily_rf=(1+annual_risk_free)**(1/periods_per_year)-1
    sigma=float((r-r[0]).std(ddof=1)) if len(r)>1 else 0.0
    return dict(total_return=float(equity[-1]/initial-1),
                annualized_return=float((equity[-1]/initial)**(periods_per_year/len(r))-1),
                annualized_volatility=sigma*np.sqrt(periods_per_year),
                sharpe=float(np.sqrt(periods_per_year)*(r.mean()-daily_rf)/sigma) if sigma>0 else None,
                max_drawdown=float(np.max(1-equity/np.maximum.accumulate(equity))),
                observations=len(r),daily_loss_risk=loss_summary(-r),equity=equity.tolist(),
                convention='daily net simple returns; equity includes pre-trade initial wealth; sample volatility; no benchmark-relative alpha')


def stress_portfolio(weights, asset_shocks, names=None):
    w=array(weights,'weights',1);shocks=array(asset_shocks,'stress shocks',2)
    portfolio_weights(w,len(w))
    if shocks.shape[1]!=len(w) or np.any(shocks<=-1):
        raise ValueError('stress dimensions/long-only weights or returns invalid')
    labels=names or [f'stress_{i}' for i in range(len(shocks))]
    if len(labels)!=len(shocks):raise ValueError('one name per shock scenario required')
    return [dict(name=str(label),portfolio_return=float(value)) for label,value in zip(labels,shocks@w)]
