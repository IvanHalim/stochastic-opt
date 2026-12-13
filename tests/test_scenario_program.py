"""Compare risk and optimization against independently formulated small problems."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.optimize import linprog
from stochastic_opt.risk import weighted_quantile, var_cvar
from stochastic_opt.scenario_program import solve_scenario_lp, InfeasibleDecision, SolverFailure, UnboundedObjective
from stochastic_opt.applications.procurement import Procurement


def tail_average(loss, p, alpha):
    left, numerator = 1-alpha, 0.
    for value, mass in sorted(zip(loss, p), reverse=True):
        used = min(left, mass)
        numerator += used*value
        left -= used
    return numerator / (1-alpha)


def test_empirical_quantile_exact_boundary_and_ties():
    assert weighted_quantile(range(10), .8) == 7
    assert weighted_quantile(range(10), np.nextafter(.8, 1)) == 8
    for weights,alpha in [([.7,.1,.2],.8),([.3,.6,.1],.9),([.1,.2,.7],.3)]:
        assert var_cvar([0,1,2],alpha,weights)['var']==1
        assert weighted_quantile([0,1,2],np.nextafter(alpha,1),weights)==2
    losses, p = [-10, 0, 0, 12, 99], [.1, .4, .45, .05, 0]
    assert var_cvar(losses,.9,p)['cvar'] == pytest.approx(tail_average(losses,p,.9))


@pytest.mark.parametrize('criterion', ['mean','cvar','mean_cvar','worst'])
def test_continuous_shared_lp_against_independent_grid(criterion):
    a = np.array([[-1.,0],[0,-2.],[1.,.5],[-100.,100.]])
    b, p, alpha = np.array([-2.,-1.,-3.,20.]), np.array([.5,.3,.2,0]), .65
    def value(x):
        loss = a @ x + b
        tail = tail_average(loss,p,alpha)
        return dict(mean=loss@p,cvar=tail,mean_cvar=loss@p+2*tail,worst=max(loss[:3]))[criterion]
    result=solve_scenario_lp(a,b,bounds=[(.1,.8),(0,1)],A_eq=[[1,1]],b_eq=[1],A_ub=[[0,1]],b_ub=[.7],
                             weights=p,criterion=criterion,risk_aversion=2,alpha=alpha)
    x = result['decision']
    assert sum(x)==pytest.approx(1) and .3-1e-8 <= x[0] <= .8+1e-8
    assert result['objective']==pytest.approx(value(x))
    assert result['objective'] <= min(value([t,1-t]) for t in np.linspace(.3,.8,501))+1e-8
    assert result['status']=='optimal' and result['feasible']
    assert result['diagnostics']['support_size']==3
    assert result['diagnostics']['max_violation']<1e-8


def test_lp_limits_and_termination(monkeypatch):
    # Bound the tail of an affine loss independently of the chosen criterion.
    constrained = solve_scenario_lp([[-2.],[1.]],bounds=[(0,3)],weights=[.8,.2],
                                    criterion='mean',alpha=.9,cvar_limit=.75)
    assert constrained['decision']==pytest.approx([.75])
    with pytest.raises(InfeasibleDecision):
        solve_scenario_lp([[0.]], [2.], bounds=[(0,1)], cvar_limit=1)
    with pytest.raises(UnboundedObjective):
        solve_scenario_lp([[-1.]], bounds=[(0,None)])
    monkeypatch.setattr('stochastic_opt.scenario_program.linprog',
                        lambda *args,**kwargs: SimpleNamespace(success=False,status=1,message='time limit'))
    with pytest.raises(SolverFailure) as error:
        solve_scenario_lp([[1.]], bounds=[(0,1)])
    assert error.value.diagnostics['solver_status']==1


def test_false_solver_success_is_checked(monkeypatch):
    monkeypatch.setattr('stochastic_opt.scenario_program.linprog',
                        lambda *args,**kwargs: SimpleNamespace(success=True,status=0,message='ok',nit=1,
                                                               x=np.array([3.,3.]),fun=3.))
    with pytest.raises(SolverFailure) as error:
        solve_scenario_lp([[1.]],bounds=[(0,1)])
    assert error.value.diagnostics['max_violation']==2


def test_procurement_explicit_extensive_form_and_information_values():
    model = Procurement()
    d, p = np.array([40,80,140]), np.array([.25,.5,.25])
    # Variables q (one column), then expedited, unmet and surplus per scenario.
    eye = np.eye(3)
    equality = np.column_stack([np.ones(3),eye,eye,-eye])
    lp = linprog(np.r_[3,6*p,12*p,-p], A_eq=equality, b_eq=d,
                 bounds=[(0,140)] + [(0,20)]*3 + [(0,None)]*6, method='highs')
    fit = model.solve(d,p)
    assert lp.success and lp.fun==pytest.approx(fit['objective'])
    assert lp.x[0]==pytest.approx(fit['order'])==120
    flows = model.recourse(fit['order'],d)
    assert np.allclose(np.r_[flows['expedited'],flows['unserved'],flows['surplus']],lp.x[1:])
    assert flows['cost']==pytest.approx([280,320,480])
    assert model.references(d,p)==pytest.approx(dict(expected_value_order=85,stochastic_order=120,
        expected_result_of_ev=376.25,recourse_problem=350,wait_and_see=255,vss=26.25,evpi=95))
    with pytest.raises(ValueError,match='scalar'):
        model.recourse(d,d)
    assert model.recourse(120,[140])['cost'][0]==flows['cost'][2]
    perm = [2,0,1]
    assert model.solve(d[perm],p[perm])['decision']==pytest.approx([120])
    assert model.solve([40,80,140,999],[.25,.5,.25,0])['decision']==pytest.approx([120])


def test_service_constraint_mass_and_complete_recourse():
    model=Procurement(order_cap=90,emergency_cap=10)
    d, p = [0,90,150], [.8,.15,.05]
    plan=model.solve(d,p,service_epsilon=.1)
    assert plan['order']==pytest.approx(80)
    flows=model.recourse(plan['order'],d)
    assert flows['unserved']==pytest.approx([0,0,60])
    assert np.dot(flows['service_failure'],p)==pytest.approx(.05)
    assert flows['balance_residual']<1e-8
    with pytest.raises(InfeasibleDecision):
        model.solve(d,p,service_epsilon=.01)
    # Perturb evaluation demand only: the same fixed order dispatches differently.
    assert model.recourse(80,[200])['unserved']==pytest.approx([110])


def test_finite_chance_constraint_can_bound_a_separate_weighted_event():
    from stochastic_opt.optimization import select_decision
    losses=[[2,2],[4,4]]
    events=[[-1,2],[0,0]]
    strict=select_decision(losses,'chance',weights=[.8,.2],epsilon=.1,event_matrix=events)
    assert strict['index']==1 and strict['event_probability']==0
    boundary=select_decision(losses,'chance',weights=[.8,.2],threshold=1.,epsilon=.2,event_matrix=events)
    assert boundary['index']==0 and boundary['event_probability']==pytest.approx(.2)
    assert boundary['risk']['mean']==2 and boundary['event_measure']=='separate'
    assert boundary['event_threshold']==1 and boundary['risk']['threshold']==0
