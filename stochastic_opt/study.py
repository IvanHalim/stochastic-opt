"""Replicated SAA under matched and misspecified procurement demand models."""
import csv
import json
from pathlib import Path
import numpy as np
from .applications.procurement import Procurement
from .risk import loss_summary, loss_objective, weighted_quantile
from .scenario_program import DecisionError
from .simulation import monte_carlo_mean
from .validation import positive_int


def draw_demand(model, size, seed):
    """Both synthetic laws have mean 80. A burst adds 85 units with probability .12."""
    rng = np.random.default_rng(seed)
    factor = rng.lognormal(-.5*.32**2, .32, size)
    if model == 'smooth':
        return 80*factor
    if model == 'burst':
        return (80-.12*85)*factor + 85*rng.binomial(1, .12, size)
    raise ValueError('unknown demand model')


def _cost_metrics(flows, alpha, criterion, risk_aversion):
    risk = loss_summary(flows['cost'], alpha)
    return dict(mean=risk['mean'], cvar=risk['cvar'], objective=loss_objective(risk, criterion, risk_aversion),
                service_failure=float(np.mean(flows['service_failure'])), balance_residual=flows['balance_residual'])


def procurement_study(*, seed, replications, scenario_counts, evaluation_size, alpha, risk_aversion, service_epsilon):
    """Cross two training laws with two holdout laws; the replication is the sampling unit."""
    positive_int(seed, 'seed', low=0, high=2**32-1)
    positive_int(replications, 'replications', low=2)
    positive_int(evaluation_size, 'evaluation scenarios', low=2)
    if not scenario_counts or len(set(scenario_counts)) != len(scenario_counts):
        raise ValueError('supply distinct training counts')
    for size in scenario_counts:
        positive_int(size, 'training scenarios', low=2)
    if not 0 < alpha < 1 or not 0 < service_epsilon < 1 or not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError('check alpha, service_epsilon and risk_aversion')
    problem = Procurement()
    models = ('smooth', 'burst')
    policies = ('expected_value', 'mean_saa', 'mean_cvar_saa', 'service_saa')
    records = []
    for rep in range(replications):
        # No evaluation stream is used to construct a decision. A larger training
        # sample extends the smaller sample within the same replication/model.
        holdouts = [draw_demand(model, evaluation_size, [seed, rep, 1, i]) for i, model in enumerate(models)]
        oracles = [float(problem.perfect_information(d).mean()) for d in holdouts]
        test_quantiles = [weighted_quantile(d, alpha) for d in holdouts]
        for i, training_model in enumerate(models):
            pool = draw_demand(training_model, max(scenario_counts), [seed, rep, 0, i])
            for size in scenario_counts:
                train = pool[:size]
                ev_order = min(float(train.mean()), problem.order_cap)
                ev_costs = [loss_summary(problem.recourse(ev_order, d)['cost'],alpha)['mean'] for d in holdouts]
                train_quantile = weighted_quantile(train, alpha)
                for policy in policies:
                    criterion = 'mean_cvar' if policy == 'mean_cvar_saa' else 'mean'
                    base = dict(replication=rep, training_model=training_model, train_size=size,
                                policy=policy, criterion=criterion)
                    try:
                        if policy == 'expected_value':
                            order, status, violation = ev_order, 'constructed', 0.
                        else:
                            fit = problem.solve(train, criterion=criterion, alpha=alpha, risk_aversion=risk_aversion,
                                                service_epsilon=service_epsilon if policy=='service_saa' else None)
                            order, status = fit['order'], fit['status']
                            violation = fit['diagnostics']['max_violation']
                        train_risk = _cost_metrics(problem.recourse(order, train), alpha, criterion, risk_aversion)
                    except DecisionError as exc:
                        records.extend(dict(base, evaluation_model=model, status=exc.status, reason=str(exc))
                                       for model in models)
                        continue
                    for j, (model, d) in enumerate(zip(models, holdouts)):
                        test = _cost_metrics(problem.recourse(order, d), alpha, criterion, risk_aversion)
                        records.append(dict(base, evaluation_model=model, status=status, order=order,
                                            train_mean=train_risk['mean'], train_cvar=train_risk['cvar'],
                                            train_objective=train_risk['objective'], train_service_failure=train_risk['service_failure'],
                                            test_mean=test['mean'], test_cvar=test['cvar'], test_objective=test['objective'],
                                            test_service_failure=test['service_failure'],
                                            test_service_target_met=float(test['service_failure'] <= service_epsilon),
                                            max_balance_residual=test['balance_residual'], max_fit_violation=violation,
                                            mean_minus_ev=float(test['mean']-ev_costs[j]), wait_and_see=oracles[j],
                                            objective_gap=test['objective']-train_risk['objective'],
                                            demand_quantile_error=train_quantile-test_quantiles[j],
                                            demand_mean_error=float(train.mean()-d.mean())))
    return records


def summarize_study(records):
    """Approximate t intervals over independent replications; preserve all failed fits."""
    groups = {}
    for row in records:
        key = (row['training_model'], row['evaluation_model'], row['train_size'], row['policy'])
        groups.setdefault(key, []).append(row)
    result = []
    for (training, evaluation, size, policy), rows in groups.items():
        good = [r for r in rows if 'order' in r]
        summary = dict(training_model=training, evaluation_model=evaluation, train_size=size, policy=policy,
                       attempted=len(rows), solved=len(good))
        if good:
            for metric in ('order','train_objective','test_mean','test_cvar','test_objective','objective_gap',
                           'test_service_failure','mean_minus_ev','demand_mean_error','demand_quantile_error','wait_and_see'):
                values = [r[metric] for r in good]
                summary[metric] = float(np.mean(values))
                if len(good) > 1:
                    summary[metric+'_interval95'] = monte_carlo_mean(values)['interval']
            summary.update(order_sd=float(np.std([r['order'] for r in good], ddof=1)) if len(good)>1 else None,
                           service_target_passes=sum(int(r['test_service_target_met']) for r in good),
                           max_fit_violation=max(r['max_fit_violation'] for r in good),
                           max_balance_residual=max(r['max_balance_residual'] for r in good))
        result.append(summary)
    return result


def save_study(config, directory):
    directory = Path(directory)
    records = procurement_study(**config)
    summaries = summarize_study(records)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'replications.csv').open('w', newline='', encoding='utf-8') as f:
        columns = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    evidence = dict(config=config, groups=summaries,
                    interval_unit='Independent paired training/evaluation replication; approximate two-sided 95% t intervals conditional on successful fits.',
                    service_target='Observed unserved-demand frequency <= service_epsilon on the holdout; mass balance checked separately.',
                    order_units='regular units committed before demand', cost_units='cost per planning period')
    (directory/'summary.json').write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return directory
