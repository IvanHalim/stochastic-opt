"""Reproduce multi-seed/model experiments; keep failures and avoid test-set tuning."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from stochastic_opt.applications.finance import finance_experiment,synthetic_history,write_returns_csv
from stochastic_opt.applications.operations import operations_experiment
from stochastic_opt.optimization import PORTFOLIO_METHODS
from stochastic_opt.report import make_bundle,save_outputs,render_dashboard


def main():
    cases=[]
    for seed in [7,11,19]:
        history=synthetic_history(252,seed)
        for model in ['bootstrap','gbm']:
            case=finance_experiment(history,seed=seed,lookback=84,scenarios=150,methods=PORTFOLIO_METHODS,scenario_method=model)
            cases.append(case)
        for kind in ['inventory','scheduling','capacity']:
            cases.append(operations_experiment(kind,seed,300,2000))
    save_outputs(make_bundle(cases),ROOT/'benchmarks/experiments')
    # Independent reconstruction, including weights, realized paths and training hashes.
    repeat=finance_experiment(synthetic_history(252,7),seed=7,lookback=84,scenarios=150,methods=PORTFOLIO_METHODS,scenario_method='bootstrap')
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    assert canonical(repeat)==canonical(cases[0]),'seeded finance experiment not exactly reproducible in this environment'
    repeated_operations=operations_experiment('inventory',7,300,2000)
    assert canonical(repeated_operations)==canonical(cases[2])
    # Four-case demo retains all ten finance methods while keeping navigation readable.
    demo=make_bundle([cases[0],cases[2],cases[3],cases[4]])
    (ROOT/'Stochastic_Opt_Demo.html').write_text(render_dashboard(demo),encoding='utf-8')
    write_returns_csv(synthetic_history(252,7),ROOT/'examples/synthetic_returns.csv')
    completed=sum(r['status']=='completed' for c in cases if c['kind']=='finance' for r in c['backtests'])
    failed=sum(r['status']=='infeasible' for c in cases if c['kind']=='finance' for r in c['backtests'])
    manifest=dict(status='passed',finance_cases=6,operations_cases=9,portfolio_methods=list(PORTFOLIO_METHODS),
                  completed_backtests=completed,infeasible_backtests=failed,scenario_models=['bootstrap','gbm'],seeds=[7,11,19],
                  exact_same_environment_reproduction=True,reproduced_finance_sha256=hashlib.sha256(canonical(repeat).encode()).hexdigest(),
                  caveat='Synthetic scenarios and a static universe. Cross-version solver equality is not promised; compare within numerical tolerances.')
    (ROOT/'benchmarks/reproducibility.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest))

if __name__=='__main__':main()
