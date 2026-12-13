import argparse
import json
from pathlib import Path
from .applications.finance import finance_experiment,synthetic_history,read_returns_csv
from .applications.operations import operations_experiment
from .optimization import PORTFOLIO_METHODS
from .report import make_bundle,save_outputs,render_dashboard
from .server import serve


def demo_bundle(seed=7,scenarios=300):
    return make_bundle([finance_experiment(synthetic_history(378,seed),seed=seed,scenarios=scenarios)]+
                       [operations_experiment(kind,seed,scenarios,2000) for kind in ['inventory','scheduling','capacity']])


def main(argv=None):
    parser=argparse.ArgumentParser(description='Model uncertainty, choose decisions and validate on unseen outcomes')
    sub=parser.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo');demo.add_argument('--seed',type=int,default=7);demo.add_argument('--scenarios',type=int,default=300);demo.add_argument('--out',default='outputs/demo')
    finance=sub.add_parser('finance');finance.add_argument('--csv',help='date plus decimal simple-return columns; omit for synthetic data')
    finance.add_argument('--methods',default='equal_weight,min_variance,mean_variance,min_cvar',help='comma-separated methods or all')
    finance.add_argument('--lookback',type=int,default=126);finance.add_argument('--rebalance',type=int,default=21)
    finance.add_argument('--scenarios',type=int,default=300);finance.add_argument('--seed',type=int,default=7)
    finance.add_argument('--model',choices=['bootstrap','gbm'],default='bootstrap');finance.add_argument('--cost-bps',type=float,default=10)
    finance.add_argument('--out',default='outputs/finance')
    operations=sub.add_parser('operations');operations.add_argument('kind',choices=['inventory','scheduling','capacity'])
    operations.add_argument('--seed',type=int,default=7);operations.add_argument('--train',type=int,default=300);operations.add_argument('--test',type=int,default=2000)
    operations.add_argument('--out',default='outputs/operations')
    app=sub.add_parser('serve');app.add_argument('--results');app.add_argument('--port',type=int,default=8768)
    report=sub.add_parser('report');report.add_argument('results');report.add_argument('--out',default='outputs/report.html')
    procurement=sub.add_parser('procurement',help='solve a two-stage demand distribution and compare information timing')
    procurement.add_argument('--demand',type=float,nargs='+',default=[40,80,140])
    procurement.add_argument('--weights',type=float,nargs='+')
    procurement.add_argument('--out',default='outputs/procurement.json')
    study=sub.add_parser('study',help='run replicated out-of-sample procurement experiments')
    study.add_argument('--config',required=True,type=Path)
    study.add_argument('--out',default='outputs/study')
    args=parser.parse_args(argv)
    try:
        if args.command=='study':
            from .study import save_study
            print('Saved',save_study(json.loads(args.config.read_text()),args.out))
            return
        if args.command=='procurement':
            from .applications.procurement import Procurement
            problem=Procurement()
            solution=problem.solve(args.demand,args.weights)
            dispatch=problem.recourse(solution['order'],args.demand)
            output=dict(demand=args.demand,weights=args.weights,solution=solution,
                        recourse={k:v.tolist() if hasattr(v,'tolist') else v for k,v in dispatch.items()},
                        references=problem.references(args.demand,args.weights))
            target=Path(args.out)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            print('Saved',target)
            return
        if args.command=='demo':bundle=demo_bundle(args.seed,args.scenarios)
        elif args.command=='finance':
            history=read_returns_csv(args.csv) if args.csv else synthetic_history(seed=args.seed)
            methods=PORTFOLIO_METHODS if args.methods=='all' else args.methods.split(',')
            bundle=make_bundle([finance_experiment(history,args.seed,args.lookback,args.rebalance,args.scenarios,args.cost_bps/10000,methods,args.model)])
        elif args.command=='operations':bundle=make_bundle([operations_experiment(args.kind,args.seed,args.train,args.test)])
        elif args.command=='serve':
            bundle=json.loads(Path(args.results).read_text()) if args.results else demo_bundle()
            serve(bundle,args.port);return
        else:
            output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(render_dashboard(json.loads(Path(args.results).read_text())),encoding='utf-8')
            print(f'Saved {output}');return
        path=save_outputs(bundle,args.out);print(f'Saved {path.resolve()}')
    except (ValueError,TypeError,OSError,KeyError) as exc:parser.error(str(exc))

if __name__=='__main__':main()
