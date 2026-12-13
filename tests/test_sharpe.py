from types import SimpleNamespace
import numpy as np
import pytest
from stochastic_opt.optimization import (portfolio_solution, InfeasibleDecision, PositiveExcessZeroVariance,
                                         UndefinedRatio, SolverFailure)
from stochastic_opt.applications.finance import finance_experiment, synthetic_history

R = np.array([[.01,.04],[.01,-.02]])


@pytest.mark.parametrize('scale',[1.,1e-8])
def test_finite_capped_sharpe_in_original_units(scale):
    result=portfolio_solution(scale*R,'max_sharpe',cap=.6)
    assert result['weights']==pytest.approx([.6,.4],abs=1e-8)
    assert result['variance']/scale**2==pytest.approx(.012**2)
    assert result['sharpe_ratio']==pytest.approx(5/6)
    assert result['objective']==pytest.approx(-5/6)


@pytest.mark.parametrize('returns,witness',[(R,[1,0]), ([[.06,-.02],[-.02,.06]],[.5,.5])])
def test_positive_zero_variance_on_support_including_offsetting_risks(returns,witness):
    returns=np.array(returns)
    scenarios=np.vstack([returns,[.9,-.4]])
    with pytest.raises(PositiveExcessZeroVariance) as error:
        portfolio_solution(scenarios,'max_sharpe',weights=[.8,.2,0])
    w=error.value.diagnostics['weights']
    assert w==pytest.approx(witness)
    assert np.ptp(returns@w)<1e-12 and np.min(returns@w)>0


def test_restricted_set_infeasible_and_nonpositive_cases():
    r=np.array([[.01,.12],[.01,-.04]])
    fit=portfolio_solution(r,'max_sharpe',min_return=.025)
    assert fit['weights']==pytest.approx([.5,.5],abs=2e-7)
    with pytest.raises(InfeasibleDecision):
        portfolio_solution(r,'max_sharpe',min_return=.2)
    with pytest.raises(UndefinedRatio):
        portfolio_solution([[.02,.04],[.02,-.04]],'max_sharpe',risk_free=.02,min_return=.02)
    assert portfolio_solution(R,'max_sharpe',risk_free=.02)['sharpe_ratio']==pytest.approx(-1/3)
    assert portfolio_solution(R,'max_sharpe',risk_free=.01)['variance']>0


def test_ratio_checks_solver_termination(monkeypatch):
    monkeypatch.setattr('stochastic_opt.optimization.minimize',
                        lambda *a,**kw: SimpleNamespace(success=False,status=9,message='iteration limit'))
    with pytest.raises(SolverFailure,match='SLSQP') as error:
        portfolio_solution(R,'max_sharpe',cap=.6)
    assert 'iteration limit' in error.value.diagnostics['termination']


def test_finance_export_preserves_degeneracy_status():
    history=synthetic_history(30)
    history['returns'][:]=.01
    case=finance_experiment(history,lookback=10,rebalance_every=3,scenarios=16,methods=['max_sharpe','equal_weight'])
    for row in [case['portfolios'][0],case['backtests'][0]]:
        assert row['status']=='positive_excess_zero_variance' and 'weights' in row['diagnostics']
    assert case['backtests'][1]['status']=='completed'


def test_finite_interior_against_tangency_weights():
    means=np.array([.08,.04])
    scenarios=means+np.array([[.1,.2],[.1,-.2],[-.1,.2],[-.1,-.2]])
    direction=np.linalg.solve(np.diag([.1**2,.2**2]),means)
    result=portfolio_solution(scenarios,'max_sharpe')
    assert result['weights']==pytest.approx(direction/direction.sum(),abs=1e-6)
    assert result['sharpe_ratio']==pytest.approx(np.sqrt(means@direction))


def test_constant_asset_can_leave_finite_risk_parity_residual():
    result=portfolio_solution(R,'risk_parity',cap=.6)
    assert result['risk_contributions']==pytest.approx([0,1])
    assert result['risk_parity_residual']==pytest.approx(.5)
