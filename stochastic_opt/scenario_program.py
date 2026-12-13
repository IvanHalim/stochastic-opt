"""Continuous first-stage decisions with convex piecewise-affine scenario losses.

Each positive-mass scenario contributes L_s(x) = max_k(a_sk @ x + b_sk).
Bounds and linear constraints act on a single shared x. See the procurement
case for a recourse value function and finance for affine portfolio losses.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .risk import loss_objective, loss_summary
from .validation import array, probabilities


class DecisionError(ValueError):
    """A well-formed decision problem without a usable finite solution."""
    status = 'decision_error'

    def __init__(self, reason, **diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


class InfeasibleDecision(DecisionError):
    status = 'infeasible'


class UnboundedObjective(DecisionError):
    status = 'unbounded'


class SolverFailure(DecisionError):
    status = 'solver_failure'


def check_lp(solved):
    """Only HiGHS status 2 reports infeasibility. Preserve the termination reason."""
    if solved.success:
        return
    error = {2: InfeasibleDecision, 3: UnboundedObjective}.get(solved.status, SolverFailure)
    raise error(str(solved.message), solver='HiGHS', solver_status=int(solved.status))


def solve_scenario_lp(slopes, intercepts=None, *, bounds, A_ub=None, b_ub=None,
                      A_eq=None, b_eq=None, weights=None, criterion='mean',
                      alpha=0.95, risk_aversion=1.0, cvar_limit=None):
    """Minimize mean, CVaR, mean + lambda*CVaR or worst loss over a polyhedron.

    slopes has shape (scenarios, pieces, decisions), or (scenarios, decisions)
    for affine losses. Intercepts match the scenario/piece axes. Supply one
    (lower, upper) bound per decision; None denotes an open end. Results use
    original cost units. Failures raise a typed DecisionError.
    """
    a = array(slopes, 'scenario slopes')
    if a.ndim not in (2, 3):
        raise ValueError('slopes require scenario, optional piece, and decision axes')
    offset_shape = a.shape[:-1]
    b = np.zeros(offset_shape) if intercepts is None else array(intercepts, 'intercepts')
    if b.shape != offset_shape:
        raise ValueError('intercepts must match the scenario and piece axes')
    if a.ndim == 2:
        a, b = a[:, None, :], b[:, None]
    scenarios, pieces, dim = a.shape
    p = probabilities(weights, scenarios)
    support = p > 0
    a, b, p = a[support], b[support], p[support]
    count = len(p)
    if not 0 < alpha < 1 or not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError('alpha must lie in (0,1) and risk_aversion must be finite and nonnegative')
    if criterion not in ('mean', 'mean_cvar', 'cvar', 'worst'):
        raise ValueError('unknown scenario LP objective')
    if cvar_limit is not None and not np.isfinite(cvar_limit):
        raise ValueError('cvar_limit must be finite')
    bounds = list(bounds)
    if len(bounds) != dim or any(len(pair) != 2 for pair in bounds):
        raise ValueError('supply a lower and upper bound for each decision')
    for lo, hi in bounds:
        if any(v is not None and not np.isfinite(v) for v in (lo, hi)):
            raise ValueError('use None for an open bound')
        if lo is not None and hi is not None and lo > hi:
            raise InfeasibleDecision('decision lower bound exceeds upper bound')

    # Variables: x, one loss epigraph z_s per scenario, optional eta, optional u_s.
    tail = criterion in ('cvar', 'mean_cvar') or cvar_limit is not None
    worst = criterion == 'worst'
    width = dim + count + int(worst) + (1 + count if tail else 0)
    z = slice(dim, dim + count)
    objective = np.zeros(width)
    lp_bounds = bounds + [(None, None)] * (count + int(worst))
    if criterion in ('mean', 'mean_cvar'):
        objective[z] = p

    def extend(matrix):
        matrix = sparse.csr_matrix(matrix)
        return sparse.hstack([matrix, sparse.csr_matrix((matrix.shape[0], width-matrix.shape[1]))], format='csr')

    def first_stage(matrix, rhs, name):
        if matrix is None and rhs is None:
            return None, None
        matrix, rhs = array(matrix, name, 2), array(rhs, name + ' rhs', 1)
        if matrix.shape != (len(rhs), dim):
            raise ValueError(f'{name} must have one column per decision and one rhs per row')
        return extend(matrix), rhs

    eye = sparse.eye(count, format='csr')
    scenario_ids = np.repeat(np.arange(count), pieces)
    loss_rows = sparse.hstack([a.reshape(-1, dim), -eye[scenario_ids]])
    rows, rhs = [extend(loss_rows)], [-b.ravel()]
    first, first_rhs = first_stage(A_ub, b_ub, 'A_ub')
    if first is not None:
        rows.append(first)
        rhs.append(first_rhs)
    equality, eq_rhs = first_stage(A_eq, b_eq, 'A_eq')
    zeros = sparse.csr_matrix((count, dim))
    if worst:
        rows.append(extend(sparse.hstack([zeros, eye, -np.ones((count, 1))])))
        rhs.append(np.zeros(count))
        objective[z.stop] = 1
    if tail:
        # eta is free, including for gains. u_s >= z_s - eta and u_s >= 0.
        prefix = sparse.csr_matrix((count, int(worst)))
        rows.append(sparse.hstack([zeros, eye, prefix, -np.ones((count, 1)), -eye]))
        rhs.append(np.zeros(count))
        tail_row = np.zeros(width)
        tail_row[-count-1] = 1
        tail_row[-count:] = p / (1-alpha)
        lp_bounds += [(None, None)] + [(0, None)] * count
        if criterion in ('mean_cvar', 'cvar'):
            objective += (risk_aversion if criterion == 'mean_cvar' else 1.0) * tail_row
        if cvar_limit is not None:
            rows.append(sparse.csr_matrix(tail_row))
            rhs.append([cvar_limit])

    matrix, limits = sparse.vstack(rows, format='csr'), np.concatenate(rhs)
    tol = 1e-8
    solved = linprog(objective, A_ub=matrix, b_ub=limits, A_eq=equality, b_eq=eq_rhs,
                     bounds=lp_bounds, method='highs',
                     options={'primal_feasibility_tolerance': tol, 'dual_feasibility_tolerance': tol})
    check_lp(solved)
    if not np.isfinite(solved.fun) or not np.all(np.isfinite(solved.x)):
        raise SolverFailure('LP returned a nonfinite solution', solver_status=int(solved.status))
    x = solved.x[:dim]
    losses = np.max(a @ x + b, axis=1)
    risk = loss_summary(losses, alpha, p)
    value = loss_objective(risk, criterion, risk_aversion)
    violation = max(0.0, float(np.max(matrix @ solved.x - limits)))
    if equality is not None:
        violation = max(violation, float(np.max(np.abs(equality @ solved.x - eq_rhs))))
    for coordinate, (lo, hi) in zip(solved.x, lp_bounds):
        if lo is not None:
            violation = max(violation, lo - coordinate)
        if hi is not None:
            violation = max(violation, coordinate - hi)
    if cvar_limit is not None:
        violation = max(violation, risk['cvar'] - cvar_limit)
    gap = abs(value - solved.fun)
    diagnostics = dict(solver='HiGHS', solver_status=int(solved.status), message=str(solved.message),
                       iterations=int(solved.nit), max_violation=float(violation), tolerance=tol,
                       objective_discrepancy=float(gap), support_size=count, scenarios=scenarios)
    if not np.isfinite(value) or violation > 10*tol or gap > 10*tol*(1+abs(value)):
        raise SolverFailure('LP solution failed independent feasibility or objective checks', **diagnostics)
    return dict(decision=x.tolist(), objective=value, status='optimal', feasible=True,
                risk=risk, criterion=criterion, diagnostics=diagnostics)
