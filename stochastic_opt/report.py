"""Portable JSON/CSV reports and an offline or live version of one viewer."""
import csv
import json
from pathlib import Path
import platform
import numpy as np
import scipy
from . import __version__


def make_bundle(cases):
    return dict(schema_version=1,cases=cases,metadata=dict(package_version=__version__,python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,seed_note='Seeds are local and explicit. Floating-point solver results can differ slightly across library versions.'))


def render_dashboard(bundle,live=False):
    template=(Path(__file__).parent/'web/index.html').read_text(encoding='utf-8')
    payload=json.dumps(dict(bundle,live=live),allow_nan=False,separators=(',',':'))
    payload=payload.replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    return template.replace('__STOCHASTIC_DATA__',payload)


def save_outputs(bundle,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    (directory/'results.json').write_text(json.dumps(bundle,indent=2,allow_nan=False),encoding='utf-8')
    (directory/'dashboard.html').write_text(render_dashboard(bundle),encoding='utf-8')
    columns=['case','seed','scenario_model','method','status','action','mean_loss','cvar_loss','event_probability','total_return','max_drawdown','sharpe','total_fees','total_traded_fraction']
    with (directory/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for case in bundle['cases']:
            if case['kind']=='finance':
                for result in case['backtests']:
                    row=dict(case='finance',seed=case['seed'],scenario_model=case['scenario_method'],method=result['method'],status=result['status'])
                    if result['status']=='completed':
                        metrics=result['performance']
                        row.update(total_return=metrics['total_return'],max_drawdown=metrics['max_drawdown'],sharpe=metrics['sharpe'],total_fees=result['total_fees'],
                                   total_traded_fraction=result.get('total_traded_fraction'),mean_loss=metrics['daily_loss_risk']['mean'],cvar_loss=metrics['daily_loss_risk']['cvar'])
                    writer.writerow(row)
            else:
                for result in case['rows']:
                    row=dict(case=case['kind'],seed=case['seed'],method=result['criterion'],status=result['status'])
                    if result['status']=='selected':row.update(action=result['action'],mean_loss=result['test_risk']['mean'],cvar_loss=result['test_risk']['cvar'],event_probability=result['event_probability'])
                    writer.writerow(row)
    return directory
