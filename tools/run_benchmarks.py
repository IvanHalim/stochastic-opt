"""Reproduce multi-seed/model experiments; keep failures and avoid test-set tuning."""
import argparse,csv,json,hashlib,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from stochastic_opt.applications.finance import finance_experiment,synthetic_history,write_returns_csv
from stochastic_opt.applications.operations import operations_experiment
from stochastic_opt.optimization import PORTFOLIO_METHODS
from stochastic_opt.report import make_bundle,save_outputs,render_dashboard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT,help='root for benchmarks, example CSV and offline demo')
    destination=parser.parse_args().out
    (destination/'examples').mkdir(parents=True,exist_ok=True)
    cases=[]
    for seed in [7,11,19]:
        history=synthetic_history(252,seed)
        for model in ['bootstrap','gbm']:
            case=finance_experiment(history,seed=seed,lookback=84,scenarios=150,methods=PORTFOLIO_METHODS,scenario_method=model)
            cases.append(case)
        for kind in ['inventory','scheduling','capacity']:
            cases.append(operations_experiment(kind,seed,300,2000))
    save_outputs(make_bundle(cases),destination/'benchmarks/experiments')
    # Independent reconstruction, including weights, realized paths and training hashes.
    repeat=finance_experiment(synthetic_history(252,7),seed=7,lookback=84,scenarios=150,methods=PORTFOLIO_METHODS,scenario_method='bootstrap')
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    assert canonical(repeat)==canonical(cases[0]),'seeded finance experiment not exactly reproducible in this environment'
    repeated_operations=operations_experiment('inventory',7,300,2000)
    assert canonical(repeated_operations)==canonical(cases[2])
    # Four-case demo retains all ten finance methods while keeping navigation readable.
    demo=make_bundle([cases[0],cases[2],cases[3],cases[4]])
    (destination/'Stochastic_Opt_Demo.html').write_text(render_dashboard(demo),encoding='utf-8')
    write_returns_csv(synthetic_history(252,7),destination/'examples/synthetic_returns.csv')
    statuses=Counter()
    with (destination/'benchmarks/portfolio_pairs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['seed','model','method','status','net_return_minus_equal_weight',
                                                'daily_cvar_minus_equal_weight','two_sided_turnover',
                                                'complete_horizons','var_exceedances','mean_realized_minus_predicted_loss'])
        writer.writeheader()
        for case in (c for c in cases if c['kind']=='finance'):
            baseline=next(r['performance'] for r in case['backtests'] if r['method']=='equal_weight')
            for row in case['backtests']:
                statuses[row['status']]+=1
                paired=dict(seed=case['seed'],model=case['scenario_method'],method=row['method'],status=row['status'])
                if row['status']=='completed':
                    metrics=row['performance']
                    full=row['horizon_forecasts']
                    paired.update(net_return_minus_equal_weight=metrics['total_return']-baseline['total_return'],
                                  daily_cvar_minus_equal_weight=metrics['daily_loss_risk']['cvar']-baseline['daily_loss_risk']['cvar'],
                                  two_sided_turnover=row['total_traded_fraction'],complete_horizons=len(full),
                                  var_exceedances=sum(f['var_exceeded'] for f in full),
                                  mean_realized_minus_predicted_loss=sum(f['realized_gross_loss']-f['expected_loss'] for f in full)/len(full))
                writer.writerow(paired)
    manifest=dict(status='passed',finance_cases=6,operations_cases=9,portfolio_methods=list(PORTFOLIO_METHODS),
                  completed_backtests=statuses['completed'],infeasible_backtests=statuses['infeasible'],termination_counts=dict(statuses),scenario_models=['bootstrap','gbm'],seeds=[7,11,19],
                  exact_same_environment_reproduction=True,reproduced_finance_sha256=hashlib.sha256(canonical(repeat).encode()).hexdigest(),
                  caveat='Synthetic scenarios and a static universe. Cross-version solver equality is not promised; compare within numerical tolerances.')
    (destination/'benchmarks/reproducibility.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest))

if __name__=='__main__':main()
