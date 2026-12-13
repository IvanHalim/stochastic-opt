import csv
import numpy as np
import pytest
from stochastic_opt.backtesting import walk_forward,rebalance_fraction
from stochastic_opt.evaluation import performance
from stochastic_opt.applications.finance import synthetic_history,finance_experiment,read_returns_csv,write_returns_csv
from stochastic_opt.applications.operations import inventory_losses,inventory_critical_fractile,project_completion,capacity_losses,operations_experiment


def test_fee_balance_cash_entry_and_full_switch():
    entry=rebalance_fraction([0,0],[1,0],.01)
    assert entry['invested_fraction']==pytest.approx(1/1.01)
    switch=rebalance_fraction([1,0],[0,1],.01)
    assert switch['invested_fraction']==pytest.approx(.99/1.01)
    assert switch['fee_fraction']==pytest.approx(.01*switch['traded_fraction'])
    assert rebalance_fraction([.5,.5],[.5,.5],.01)['fee_fraction']==pytest.approx(0)


def test_buy_and_hold_drifts_without_phantom_daily_rebalancing():
    r=np.array([[0,0],[0,0],[.1,0],[.1,0],[.1,0]])
    result=walk_forward(r,'equal_weight',lookback=2,rebalance_every=5,scenarios=10,cost_rate=0)
    assert result['performance']['equity'][-1]==pytest.approx(.5*1.1**3+.5)
    assert result['end_weights'][-1][0]==pytest.approx(.5*1.1**3/(.5*1.1**3+.5))
    assert result['performance']['equity'][-1]!=pytest.approx(1.05**3)


def test_fees_included_before_first_test_return_and_drawdown():
    r=np.zeros((8,2))
    result=walk_forward(r,'equal_weight',lookback=3,rebalance_every=2,scenarios=10,cost_rate=.01)
    equity=result['performance']['equity']
    assert equity[0]==1
    assert equity[1]==pytest.approx(1/1.01)
    assert equity[-1]==pytest.approx(1/1.01)
    assert result['performance']['max_drawdown']==pytest.approx(1-1/1.01)


@pytest.mark.parametrize('scenario_method',['bootstrap','gbm'])
def test_future_perturbation_cannot_change_past_decisions(scenario_method):
    r=synthetic_history(130,8)['returns']
    changed=r.copy();changed[100:]=-.15
    a=walk_forward(r,'min_cvar',lookback=42,rebalance_every=14,scenarios=70,scenario_method=scenario_method)
    b=walk_forward(changed,'min_cvar',lookback=42,rebalance_every=14,scenarios=70,scenario_method=scenario_method)
    for ra,rb in zip(a['rebalances'],b['rebalances']):
        assert ra['train_end_exclusive']==ra['test_index']
        if ra['test_index']<=100:
            assert ra['weights']==pytest.approx(rb['weights'])
            assert ra['training_sha256']==rb['training_sha256']
    assert a['net_returns'][:58]==pytest.approx(b['net_returns'][:58])


def test_backtest_repeatability_and_failed_strategy_not_replaced():
    history=synthetic_history(100)
    a=walk_forward(history['returns'],lookback=42,scenarios=40)
    b=walk_forward(history['returns'],lookback=42,scenarios=40)
    assert a['net_returns']==b['net_returns']
    from stochastic_opt.optimization import InfeasibleDecision
    with pytest.raises(InfeasibleDecision):walk_forward(history['returns'],lookback=42,scenarios=40,parameters={'min_return':5})


def test_csv_roundtrip_and_rejection(tmp_path):
    history=synthetic_history(30)
    path=tmp_path/'returns.csv';write_returns_csv(history,path)
    loaded=read_returns_csv(path)
    assert loaded['returns']==pytest.approx(history['returns'])
    for text in ['date,A,A\n2020-01-01,.1,.1\n','date,A\n2020-01-02,.1\n2020-01-01,.2\n',
                 'date,A\n2020-01-01,nan\n2020-01-02,.2\n','date,A\n2020-01-01,-1\n2020-01-02,.2\n',
                 'date,A\n2020-01-01,\n2020-01-02,.2\n']:
        path.write_text(text)
        with pytest.raises(ValueError):read_returns_csv(path)


def test_initial_wealth_in_drawdown_and_zero_volatility():
    result=performance([-.1,.1])
    assert result['max_drawdown']==pytest.approx(.1)
    assert result['total_return']==pytest.approx(-.01)
    assert performance([0,0])['sharpe'] is None


def test_inventory_hand_costs_and_fractile():
    assert inventory_losses([5],[8],purchase=2,sale=5,salvage=1,shortage=3)[0,0]==10-25+9
    assert inventory_losses([10],[8],purchase=2,sale=5,salvage=1,shortage=3)[0,0]==20-40-2
    assert inventory_critical_fractile(4,9,1,2)==pytest.approx(.7)


def test_project_parallel_paths_and_cycle_rejection():
    durations=np.array([[2,3,5,1],[1,6,2,3]])
    parents=[[],[0],[0],[1,2]]
    assert project_completion(durations,parents)==pytest.approx([8,10])
    with pytest.raises(ValueError):project_completion([[1,2]],[[1],[0]])


def test_capacity_cost_contract():
    assert capacity_losses([2],[250],per_server=25,capacity=100,overflow_cost=2)[0,0]==150


@pytest.mark.parametrize('kind',['inventory','scheduling','capacity'])
def test_held_out_operations_and_empirical_chance_label(kind):
    case=operations_experiment(kind,train_size=100,test_size=200)
    for row in case['rows']:
        if row['status']=='selected':
            assert row['test_risk']['scenarios']==200
            assert 0<=row['event_probability']<=1
    assert 'do not certify' in case['limitations']


def test_end_to_end_finance_all_methods():
    from stochastic_opt.optimization import PORTFOLIO_METHODS
    case=finance_experiment(synthetic_history(100),lookback=42,scenarios=70,methods=PORTFOLIO_METHODS)
    assert len(case['portfolios'])==len(PORTFOLIO_METHODS)
    assert len(case['backtests'])==len(PORTFOLIO_METHODS)
    assert all(r['status'] in ('completed','infeasible') for r in case['backtests'])
    assert 'SYNTHETIC' in case['provenance']


def test_backtest_rejects_nonchronological_date_labels():
    with pytest.raises(ValueError):walk_forward(np.zeros((4,2)),lookback=2,dates=['2020-01-01','2020-01-03','2020-01-02','2020-01-04'])


def test_short_bootstrap_samples_the_entire_window():
    from stochastic_opt.simulation import block_bootstrap
    history=np.array([[.01],[.02],[.09]])
    sample=block_bootstrap(history,scenarios=200,horizon=1,block_size=3,seed=2)
    assert set(np.round(sample[:,0],2))=={.01,.02,.09}
    mixed=block_bootstrap(history,scenarios=200,horizon=4,block_size=3,seed=2)
    terminal=(1+mixed[:,0])/np.prod(1+history)-1
    assert set(np.round(terminal,2))=={.01,.02,.09}


def test_benchmark_independent_dollar_ledger_and_forecast_horizon():
    r=np.array([[0.,0.],[0.,0.],[.2,-.1],[0.,0.],[0.,.3]])
    fee=.01
    initial_purchase=1/(1+fee)
    before_second=1.05*initial_purchase
    # At equal target weights, selling A and buying B trades a total of .15*v0.
    second_notional=.15*initial_purchase
    after_second=before_second-fee*second_notional
    result=walk_forward(r,'equal_weight',lookback=2,rebalance_every=2,scenarios=20,cost_rate=fee)
    assert result['performance']['equity']==pytest.approx([1,before_second,before_second,1.15*after_second])
    assert result['total_fees']==pytest.approx(fee*(initial_purchase+second_notional))
    assert result['total_traded_fraction']==pytest.approx(initial_purchase+second_notional/before_second)
    forecasts=result['horizon_forecasts']
    assert len(forecasts)==1 and forecasts[0]['test_index']==2
    assert forecasts[0]['realized_gross_loss']==pytest.approx(-.05)
    assert forecasts[0]['expected_loss']==pytest.approx(0)


def test_reported_ratio_distinguishes_constant_from_small_returns():
    assert performance([.01]*10)['sharpe'] is None
    assert performance([1e-16,3e-16])['sharpe']==pytest.approx(np.sqrt(252)*np.sqrt(2))
