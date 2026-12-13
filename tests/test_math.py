import numpy as np
import pytest
from stochastic_opt.risk import var_cvar,loss_summary,exponential_certainty_equivalent
from stochastic_opt.optimization import select_decision,portfolio_solution,simplex_grid,InfeasibleDecision,PORTFOLIO_METHODS
from stochastic_opt.processes import brownian_paths,gbm_paths,ou_paths,euler_maruyama,calibrate_gbm
from stochastic_opt.simulation import block_bootstrap,monte_carlo_mean,wilson_interval,return_scenarios
from stochastic_opt.validation import covariance_root


@pytest.mark.parametrize('losses,p,alpha,var,cvar',[
    ([0,10],[.95,.05],.9,0,5),([0,1,2,3],None,.6,2,2.625),
    ([-3,-2],None,.5,-3,-2),([4,4,4],None,.95,4,4),
    ([-100,1,5],[0,.75,.25],.75,1,5),([0,10],[.5,.5],.75,10,10)])
def test_discrete_tail_mass(losses,p,alpha,var,cvar):
    result=var_cvar(losses,alpha,p)
    assert result['var']==pytest.approx(var)
    assert result['cvar']==pytest.approx(cvar)


@pytest.mark.parametrize('alpha',[0,1,-1,float('nan')])
def test_invalid_tail_level(alpha):
    with pytest.raises(ValueError):var_cvar([1,2],alpha)


def test_risk_translation_and_exponential_utility():
    a=np.array([-2,3,9.]);p=[.2,.5,.3]
    assert var_cvar(a+7,.8,p)['cvar']==pytest.approx(var_cvar(a,.8,p)['cvar']+7)
    assert exponential_certainty_equivalent(a,0,p)==pytest.approx(np.dot(a,p))
    assert exponential_certainty_equivalent(a,.1,p)>=np.dot(a,p)
    assert exponential_certainty_equivalent([4,4],.2)==pytest.approx(4)
    assert np.isfinite(exponential_certainty_equivalent([1e6,1e6+1],1))


def test_decision_theory_hand_calculation():
    loss=np.array([[0,10],[4,4],[10,0]])
    assert select_decision(loss,'mean')['index']==1
    assert select_decision(loss,'worst')['index']==1
    assert select_decision(loss,'minimax_regret')['index']==1
    assert select_decision(loss,'chance',threshold=3,epsilon=.5)['index']==0
    with pytest.raises(InfeasibleDecision):select_decision(loss,'chance',threshold=3,epsilon=.1)
    # Zero-probability worlds must not affect minimax criteria.
    assert select_decision([[0,1000],[1,0]],'worst',weights=[1,0])['index']==0


def test_cvar_lp_against_analytic_solution_and_grid():
    r=np.array([[.1,-.1],[-.1,.1],[.05,.05]])
    solved=portfolio_solution(r,'min_cvar',alpha=.8)
    assert solved['weights']==pytest.approx([.5,.5],abs=1e-7)
    assert solved['risk']['cvar']==pytest.approx(0,abs=1e-9)
    grid=simplex_grid(2,100)
    costs=[var_cvar(-r@w,.8)['cvar'] for w in grid]
    assert solved['objective']<=min(costs)+1e-8
    gains=np.array([[.02,.04],[.03,.05]])
    assert portfolio_solution(gains,'min_cvar',alpha=.8)['objective']<0


def test_weighted_cvar_lp_and_constraints():
    r=np.array([[.1,-.1],[-.2,.04],[.05,.02]])
    p=np.array([.8,.1,.1])
    solved=portfolio_solution(r,'mean_cvar',weights=p,alpha=.8,risk_aversion=2,cap=.8)
    w=np.array(solved['weights'])
    assert solved['objective']==pytest.approx(-p@r@w+2*var_cvar(-r@w,.8,p)['cvar'],abs=1e-8)
    assert max(w)<=.8+1e-8
    with pytest.raises(InfeasibleDecision):portfolio_solution(r,'min_cvar',min_return=.5)
    with pytest.raises(InfeasibleDecision):portfolio_solution(r,'min_cvar',cvar_limit=-.5)
    with pytest.raises(InfeasibleDecision):portfolio_solution(r,cap=.4)


def test_variance_and_risk_parity_analytic():
    r=np.array([[.1,.2],[.1,-.2],[-.1,.2],[-.1,-.2]])
    assert portfolio_solution(r,'min_variance')['weights']==pytest.approx([.8,.2],abs=2e-6)
    assert portfolio_solution(r,'risk_parity')['weights']==pytest.approx([2/3,1/3],abs=2e-5)
    assert portfolio_solution(r,'robust')['risk']['worst']<=.1+1e-8


@pytest.mark.parametrize('method',PORTFOLIO_METHODS)
def test_portfolio_methods_are_feasible_and_labeled(method):
    r=np.array([[.1,.03,.02],[-.05,.01,.04],[.03,.02,-.01],[-.02,.01,.02]])
    solved=portfolio_solution(r,method,loss_threshold=.2,epsilon=.2)
    w=np.array(solved['weights'])
    assert w.sum()==pytest.approx(1,abs=1e-7)
    assert w.min()>=-1e-8
    assert solved['risk']['cvar']==pytest.approx(var_cvar(-r@w)['cvar'])
    if method=='chance':assert 'grid' in solved['optimality']
    if method in ('max_sharpe','risk_parity'):assert 'no global' in solved['optimality']


def test_brownian_moments_and_reproducibility():
    paths=brownian_paths(paths=30000,steps=20,dt=.05,seed=42)
    assert abs(paths[:,-1].mean())<.025
    assert paths[:,-1].var()==pytest.approx(1,abs=.025)
    assert np.all(paths[:,0]==0)
    assert np.array_equal(brownian_paths(paths=10,seed=9),brownian_paths(paths=10,seed=9))


def test_gbm_moments_correlation_and_deterministic_limit():
    covariance=np.array([[.04,.015],[.015,.09]])
    paths=gbm_paths([100,50],[.08,.03],covariance,paths=40000,steps=1,dt=1,seed=11)
    terminal=paths[:,-1]
    assert terminal[:,0].mean()==pytest.approx(100*np.exp(.08),rel=.005)
    logs=np.log(terminal/np.array([100,50]))
    assert np.cov(logs,rowvar=False)==pytest.approx(covariance,abs=.0015)
    assert np.all(paths>0)
    deterministic=gbm_paths([2],[.1],[[0]],paths=2,steps=4,dt=.25)
    assert deterministic[0,-1,0]==pytest.approx(2*np.exp(.1))


def test_covariance_and_process_input_rejections():
    for bad in [[[1,2],[2,1]],[[1,1],[0,1]],[[float('nan')]]]:
        with pytest.raises(ValueError):covariance_root(bad)
    root=covariance_root([[1,1],[1,1]])
    assert root@root.T==pytest.approx(np.ones((2,2)))
    with pytest.raises(ValueError):gbm_paths([0],[.1],[[.1]])
    with pytest.raises(ValueError):brownian_paths(dt=0)


def test_ou_exact_mean_variance_and_euler_limit():
    paths=ou_paths(initial=2,mean=1,theta=.7,sigma=.4,paths=30000,steps=10,dt=.1,seed=7)
    assert paths[:,-1].mean()==pytest.approx(1+np.exp(-.7),abs=.008)
    assert paths[:,-1].var()==pytest.approx(.4**2*(1-np.exp(-1.4))/1.4,abs=.002)
    em=euler_maruyama(lambda t,x:np.ones_like(x)*2,lambda t,x:np.zeros_like(x),initial=1,paths=2,steps=10,dt=.1)
    assert em[:,-1]==pytest.approx([3,3])


def test_calibration_log_drift_convention():
    r=np.array([[.01,.02],[-.02,.01],[.03,-.01],[.02,.01]])
    model=calibrate_gbm(r,252,shrinkage=0)
    logs=np.log1p(r)
    assert model['drift']-.5*np.diag(model['covariance'])==pytest.approx(logs.mean(axis=0)*252)
    assert model['covariance']==pytest.approx(np.cov(logs,rowvar=False)*252)


def test_bootstrap_preserves_rows_and_compounds():
    r=np.array([[.01,.02],[.03,.04],[-.02,.01],[.04,-.01]])
    sampled=block_bootstrap(r,scenarios=100,horizon=1,block_size=1,seed=3)
    for row in sampled:assert any(np.allclose(row,source) for source in r)
    constant=np.tile([.01,.02],(10,1))
    assert block_bootstrap(constant,5,3,2)==pytest.approx(np.tile((1+np.array([.01,.02]))**3-1,(5,1)))
    assert return_scenarios(constant,5,3,method='gbm').shape==(5,2)


def test_confidence_intervals_and_standard_error():
    result=monte_carlo_mean([1,2,3,4])
    assert result['mean']==2.5
    assert result['standard_error']==pytest.approx(np.std([1,2,3,4],ddof=1)/2)
    assert wilson_interval(0,100)[0]==pytest.approx(0,abs=1e-15)
    assert wilson_interval(0,100)[1]>0
    assert wilson_interval(100,100)[1]==pytest.approx(1)


def test_degenerate_risk_objectives_and_parameter_typos():
    from stochastic_opt.distributions import sample_distribution
    from stochastic_opt.optimization import PositiveExcessZeroVariance, UndefinedRatio
    with pytest.raises(PositiveExcessZeroVariance):
        portfolio_solution(np.full((5,2),.01),'max_sharpe')
    with pytest.raises(UndefinedRatio):
        portfolio_solution(np.full((5,2),.01),'risk_parity')
    with pytest.raises(ValueError):sample_distribution('normal',10,locc=1)
    with pytest.raises(ValueError):loss_summary([1,2],threshold=float('nan'))
    r=np.array([[.1,.2],[.1,-.2],[-.1,.2],[-.1,-.2]])
    solved=portfolio_solution(r,'risk_parity')
    assert solved['risk_parity_residual']<1e-5
    assert sum(solved['risk_contributions'])==pytest.approx(1)
