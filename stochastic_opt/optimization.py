"""Domain-independent finite decisions and scenario-based portfolio optimization."""
import math
import numpy as np
from scipy.optimize import linprog, minimize
from .scenario_program import DecisionError, InfeasibleDecision, SolverFailure, check_lp, solve_scenario_lp
from .validation import array, probabilities, positive_int, returns_array, portfolio_weights
from .risk import var_cvar, loss_objective, loss_summary, exponential_certainty_equivalent


def select_decision(loss_matrix, criterion='mean', weights=None, alpha=0.95,
                    risk_aversion=1.0, threshold=0.0, epsilon=0.05, *, event_matrix=None):
    """Score each action. A chance constraint may bound a separate event measure."""
    losses = array(loss_matrix,'action-by-scenario loss matrix',2)
    p = probabilities(weights,losses.shape[1])
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError('risk_aversion must be nonnegative and finite')
    if not np.isfinite(threshold) or not 0 <= epsilon <= 1 or not 0 < alpha < 1:
        raise ValueError('invalid threshold, epsilon or alpha')
    events = losses
    if event_matrix is not None:
        events = array(event_matrix, 'action-by-scenario event measures', 2)
        if criterion != 'chance' or events.shape != losses.shape:
            raise ValueError('event_matrix requires chance selection and must match the loss matrix')
    means = losses@p
    feasible = np.ones(len(losses),dtype=bool)
    if criterion == 'mean': scores = means
    elif criterion == 'cvar': scores = np.array([var_cvar(row,alpha,p)['cvar'] for row in losses])
    elif criterion == 'mean_cvar':
        scores = np.array([loss_objective(loss_summary(row,alpha,p),criterion,risk_aversion) for row in losses])
    elif criterion == 'worst': scores = losses[:,p>0].max(axis=1)
    elif criterion == 'minimax_regret': scores = (losses[:,p>0]-losses[:,p>0].min(axis=0)).max(axis=1)
    elif criterion == 'utility': scores = np.array([exponential_certainty_equivalent(row,risk_aversion,p) for row in losses])
    elif criterion == 'chance':
        event_rates = (events>threshold)@p
        feasible = event_rates <= epsilon+1e-12
        scores = means
    else: raise ValueError('unknown decision criterion')
    if not feasible.any():
        raise InfeasibleDecision('no candidate satisfies the empirical chance constraint')
    index = int(np.argmin(np.where(feasible,scores,np.inf)))
    result = dict(index=index, criterion=criterion, objective=float(scores[index]),
                feasible_candidates=int(feasible.sum()), candidates=len(losses),
                scope='optimal over the supplied finite candidates and scenarios',
                risk=loss_summary(losses[index],alpha,p,threshold if event_matrix is None else 0.0))
    if criterion == 'chance':
        result.update(event_probability=float(event_rates[index]), event_threshold=threshold,
                      epsilon=epsilon, event_measure='separate' if event_matrix is not None else 'loss')
    return result


def simplex_grid(assets, resolution=10, cap=1.0):
    positive_int(assets,'assets',high=6)
    positive_int(resolution,'grid resolution',high=100)
    if math.comb(resolution+assets-1,assets-1)>100000:
        raise ValueError('simplex grid limited to 100000 candidates')
    if not np.isfinite(cap) or not 1/assets <= cap <= 1:
        raise InfeasibleDecision('cap must permit weights summing to one')
    rows=[]
    def visit(prefix, remaining, left):
        if left==1:
            row=prefix+[remaining]
            if max(row)/resolution<=cap+1e-12: rows.append(row)
        else:
            for value in range(remaining+1): visit(prefix+[value],remaining-value,left-1)
    visit([],resolution,assets)
    if not rows: raise InfeasibleDecision('no feasible weights at this grid resolution')
    return np.asarray(rows,dtype=float)/resolution


class PositiveExcessZeroVariance(DecisionError):
    """A feasible witness has constant returns strictly above the risk-free rate."""
    status = 'positive_excess_zero_variance'


class UndefinedRatio(DecisionError):
    status = 'undefined_ratio'


def _unit_scale(vector):
    scale = np.max(np.abs(vector))
    return vector / scale if scale else vector.copy()


def _return_constraints(mean, cap, min_return):
    """Find the largest feasible mean by filling assets in decreasing mean order."""
    n = len(mean)
    left = 1.0
    best = np.zeros(n)
    for j in np.argsort(-mean, kind='stable'):
        best[j] = min(left, cap)
        left -= best[j]
    target = None if min_return is None else _unit_scale(mean - min_return)
    if target is not None and target @ best < -64*np.finfo(float).eps:
        raise InfeasibleDecision('return target exceeds the maximum under the weight cap',
                                 maximum_mean_return=float(mean @ best))
    return best, target


def _ratio_domain(active_returns, excess, cap, target, starts):
    """Check for constant portfolio payoffs on the positive-probability support."""
    n = active_returns.shape[1]
    diff = active_returns - active_returns[0]
    row_scale = np.max(np.abs(diff), axis=1)
    nonzero = row_scale > 0
    relative = diff[nonzero] / row_scale[nonzero, None]
    # Orthonormal rows avoid submitting thousands of redundant equalities to HiGHS.
    _, singular, axes = np.linalg.svd(relative, full_matrices=False)
    eps = np.finfo(float).eps
    rank = int(np.count_nonzero(singular > eps * max(relative.shape) * singular.max(initial=0)))
    basis = axes[:rank]

    def constant(w):
        return np.all(np.abs(relative @ w) <= 64*eps*(np.abs(relative) @ np.abs(w)))

    def lp(cost, rows):
        return linprog(cost, A_eq=rows, b_eq=np.r_[1., np.zeros(len(rows)-1)],
                       A_ub=None if target is None else -target[None, :],
                       b_ub=None if target is None else [0.], bounds=[(0, cap)]*n,
                       method='highs', options={'primal_feasibility_tolerance': 1e-10,
                                                'dual_feasibility_tolerance': 1e-10})

    if excess is not None and rank < n:
        result = lp(-_unit_scale(excess), np.vstack([np.ones(n), basis]))
        if result.status != 2:  # Empty zero-risk subset is normal for a finite problem.
            check_lp(result)
            w = result.x
            if (not constant(w) or np.max(w) > cap+64*eps or np.min(w) < -64*eps
                    or (target is not None and target @ w < -64*eps)):
                raise SolverFailure('could not verify the proposed zero-variance witness')
            if excess @ w > 64*eps*(np.abs(excess) @ np.abs(w)):
                raise PositiveExcessZeroVariance('feasible constant payoff exceeds the risk-free return',
                                                 weights=w.tolist(), excess_return=float(excess @ w))

    def risky_feasible(w):
        return not constant(w) and (target is None or target @ w >= -64*eps)

    risky = [w for w in starts if risky_feasible(w)]
    if not risky:
        # All trial starts can lie on a zero-risk face. A nonconstant feasible
        # payoff exists iff some row-space coordinate attains a nonzero extremum.
        for row in basis:
            for sign in (1, -1):
                result = lp(sign*row, np.ones((1, n)))
                check_lp(result)
                if risky_feasible(result.x):
                    risky.append(result.x)
        if not risky:
            raise UndefinedRatio('every feasible portfolio has zero scenario variance')
    return risky, constant


def portfolio_solution(returns, method='min_cvar', weights=None, alpha=0.95, risk_aversion=5.0,
                       cap=1.0, min_return=None, cvar_limit=None, loss_threshold=0.05,
                       epsilon=0.10, grid_resolution=10, risk_free=0.0):
    """All return/risk parameters use the same horizon as the scenario rows."""
    returns = returns_array(returns)
    m, n = returns.shape
    p = probabilities(weights, m)
    if not np.isfinite(cap) or not 1/n <= cap <= 1:
        raise InfeasibleDecision('weight cap must be in [1/assets,1]')
    if not 0 < alpha < 1 or not np.isfinite(risk_aversion) or risk_aversion < 0 or not np.isfinite(risk_free):
        raise ValueError('invalid risk parameters')
    if min_return is not None and not np.isfinite(min_return):
        raise ValueError('min_return must be finite')
    if cvar_limit is not None and (not np.isfinite(cvar_limit) or method not in ('min_cvar', 'mean_cvar')):
        raise ValueError('cvar_limit is finite and supported only by CVaR methods')
    if method not in PORTFOLIO_METHODS:
        raise ValueError('unknown portfolio method')
    active = returns[p > 0]
    relative = active - active[0]
    offset = p[p > 0] @ relative
    mean = active[0] + offset
    excess = (active[0] - risk_free) + offset
    root = np.sqrt(p[p > 0, None]) * (relative - offset)
    covariance = root.T @ root
    best, target = _return_constraints(mean, cap, min_return)
    equal = np.full(n, 1/n)
    status, optimality, objective = 'constructed', 'baseline', None
    diagnostics = {}
    if method == 'equal_weight':
        w = equal
    elif method == 'chance':
        grid = simplex_grid(n, grid_resolution, cap)
        if target is not None:
            grid = grid[grid @ target >= -1e-10]
        if not len(grid):
            raise InfeasibleDecision('no grid portfolio meets return target')
        if len(grid)*m > 10_000_000:
            raise ValueError('chance grid/scenario product too large')
        picked = select_decision(-grid @ returns.T, 'chance', p, alpha, threshold=loss_threshold, epsilon=epsilon)
        w = grid[picked['index']]
        objective = picked['objective']
        status, optimality = 'finite_grid', 'best feasible point on the supplied simplex grid'
    elif method in ('min_cvar', 'mean_cvar', 'robust'):
        criterion = {'min_cvar': 'cvar', 'mean_cvar': 'mean_cvar', 'robust': 'worst'}[method]
        result = solve_scenario_lp(-returns, bounds=[(0, cap)]*n, A_eq=[np.ones(n)], b_eq=[1],
                                   A_ub=None if target is None else [-target],
                                   b_ub=None if target is None else [0], weights=p, criterion=criterion,
                                   alpha=alpha, risk_aversion=risk_aversion, cvar_limit=cvar_limit)
        w, objective = np.asarray(result['decision']), result['objective']
        diagnostics = result['diagnostics']
        status, optimality = 'optimal', 'global finite-scenario LP optimum within solver tolerance'
    else:
        scale = max(float(np.trace(covariance)), np.finfo(float).tiny)
        starts = [equal]
        ratio = method in ('max_sharpe', 'risk_parity')
        if ratio:
            for j in range(n):
                corner = np.full(n, (1-cap)/max(1, n-1))
                corner[j] = cap
                starts.append(corner)
        starts.append(best)
        if ratio:
            starts, constant = _ratio_domain(active, excess if method == 'max_sharpe' else None,
                                             cap, target, starts)
        if method == 'max_sharpe':
            scaled_root = root / np.max(np.abs(root))
            scaled_excess = _unit_scale(excess)

        def objective_fn(w):
            variance = float(np.linalg.norm(root @ w)**2)
            if method == 'min_variance':
                return variance / scale
            if method == 'mean_variance':
                return (risk_aversion*variance - mean @ w) / max(scale, 0.01)
            if method == 'expected_utility':
                return -float(p @ np.log1p(returns @ w))
            if method == 'max_sharpe':
                # Evaluate the gradient in dimensionless units. Zero-risk endpoints
                # with nonpositive excess are outside the finite ratio's domain.
                spread = scaled_root @ w
                sd = np.linalg.norm(spread)
                if sd == 0 or constant(w):
                    return 1e15, np.zeros(n)
                reward = scaled_excess @ w
                return -reward/sd, ((reward/sd)*(scaled_root.T @ (spread/sd)) - scaled_excess)/sd
            if variance == 0 or constant(w):
                return 1e15
            contributions = w*(covariance @ w)/variance
            return float(np.sum((contributions-1/n)**2))

        constraints = [dict(type='eq', fun=lambda w: w.sum()-1)]
        if target is not None:
            constraints.append(dict(type='ineq', fun=lambda w: target @ w))
        candidates, messages = [], []
        for start in np.unique(starts, axis=0):
            solved = minimize(objective_fn, start, method='SLSQP', jac=True if method == 'max_sharpe' else None,
                              bounds=[(0, cap)]*n, constraints=constraints, options=dict(maxiter=1000, ftol=1e-12))
            messages.append(str(solved.message))
            if not solved.success or not np.isfinite(solved.fun):
                continue
            try:
                portfolio_weights(solved.x, n, cap)
            except ValueError:
                continue
            if target is not None and target @ solved.x < -1e-8:
                continue
            if ratio and constant(solved.x):
                continue
            candidates.append(solved)
        if not candidates:
            raise SolverFailure('SLSQP returned no verified finite solution', termination=messages)
        solved = min(candidates, key=lambda r: r.fun)
        w, objective = solved.x, float(solved.fun)
        if method == 'max_sharpe':
            objective = -float(excess @ w / np.linalg.norm(root @ w))
        status = 'converged'
        optimality = 'multi-start numerical solution with no global optimality guarantee' if ratio else 'numerical convex solution'
        diagnostics = dict(solver='SLSQP', solver_status=int(solved.status), message=str(solved.message),
                           starts=len(messages), successful_starts=len(candidates), iterations=int(solved.nit))
    w = portfolio_weights(w, n, cap)
    if target is not None and target @ w < -1e-8:
        raise InfeasibleDecision('selected portfolio does not satisfy return target')
    variance = float(np.linalg.norm(root @ w)**2)
    if method == 'risk_parity' and variance == 0:
        raise UndefinedRatio('selected portfolio has zero variance')
    contributions = (w*(covariance @ w)/variance).tolist() if variance > 0 else None
    risk = loss_summary(-returns @ w, alpha, p)
    return dict(method=method, weights=w.tolist(), mean_return=float(mean @ w), variance=variance,
                risk=risk, risk_contributions=contributions, feasible=True, diagnostics=diagnostics,
                risk_parity_residual=float(np.max(np.abs(np.array(contributions)-1/n))) if method=='risk_parity' else None,
                objective=objective, status=status, optimality=optimality,
                sharpe_ratio=-objective if method=='max_sharpe' else None,
                parameters=dict(alpha=alpha, risk_aversion=risk_aversion, cap=cap, min_return=min_return,
                                cvar_limit=cvar_limit, loss_threshold=loss_threshold, epsilon=epsilon,
                                grid_resolution=grid_resolution, risk_free=risk_free))


PORTFOLIO_METHODS=('equal_weight','min_variance','mean_variance','max_sharpe','expected_utility','min_cvar','mean_cvar','robust','chance','risk_parity')
