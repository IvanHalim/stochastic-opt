import numpy as np
import pytest
from stochastic_opt import study

CONFIG=dict(seed=92,replications=3,scenario_counts=[16,40],evaluation_size=120,
            alpha=.90,risk_aversion=.5,service_epsilon=.1)


def test_replication_pairing_uncertainty_and_frozen_training(monkeypatch):
    rows=study.procurement_study(**CONFIG)
    assert rows==study.procurement_study(**CONFIG)
    assert len(rows)==3*2*2*2*4
    groups=study.summarize_study(rows)
    mean=next(g for g in groups if (g['training_model'],g['evaluation_model'],g['train_size'],g['policy'])
              ==('smooth','burst',40,'mean_saa'))
    subset=[r for r in rows if all(r[k]==mean[k] for k in ('training_model','evaluation_model','train_size','policy'))]
    assert mean['solved']==3 and mean['order_sd']==pytest.approx(np.std([r['order'] for r in subset],ddof=1))
    deltas=np.array([r['mean_minus_ev'] for r in subset])
    width=4.30265273*deltas.std(ddof=1)/np.sqrt(3)
    assert mean['mean_minus_ev_interval95']==pytest.approx([deltas.mean()-width,deltas.mean()+width])
    for row in rows:
        if 'order' in row:
            assert row['test_mean'] >= row['wait_and_see']-1e-7
            assert row['max_balance_residual']<1e-8
            if row['policy']=='service_saa':
                assert row['train_service_failure']<=CONFIG['service_epsilon']+1e-10
    draw=study.draw_demand
    monkeypatch.setattr(study,'draw_demand',lambda model,n,seed: draw(model,n,seed)+(50 if seed[2]==1 else 0))
    changed=study.procurement_study(**CONFIG)
    assert [r.get('order') for r in changed]==[r.get('order') for r in rows]
    assert changed[0]['test_mean']>rows[0]['test_mean']
