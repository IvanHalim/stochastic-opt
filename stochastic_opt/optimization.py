"""Domain-independent finite decisions and scenario-based portfolio optimization."""
import math
import numpy as np
from scipy.optimize import linprog, minimize
from scipy import sparse
from .validation import array, probabilities, positive_int, returns_array, portfolio_weights
from .risk import var_cvar, loss_summary, exponential_certainty_equivalent


class InfeasibleDecision(ValueError):
    """No decision satisfies the supplied empirical/model constraints."""


def select_decision(loss_matrix, criterion='mean', weights=None, alpha=0.95,
                    risk_aversion=1.0, threshold=0.0, epsilon=0.05):
    losses = array(loss_matrix,'action-by-scenario loss matrix',2)
    p = probabilities(weights,losses.shape[1])
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError('risk_aversion must be nonnegative and finite')
    if not np.isfinite(threshold) or not 0 <= epsilon <= 1 or not 0 < alpha < 1:
        raise ValueError('invalid threshold, epsilon or alpha')
    means = losses@p
    feasible = np.ones(len(losses),dtype=bool)
    if criterion == 'mean': scores = means
    elif criterion == 'cvar': scores = np.array([var_cvar(row,alpha,p)['cvar'] for row in losses])
    elif criterion == 'mean_cvar': scores = means+risk_aversion*np.array([var_cvar(row,alpha,p)['cvar'] for row in losses])
    elif criterion == 'worst': scores = losses[:,p>0].max(axis=1)
    elif criterion == 'minimax_regret': scores = (losses[:,p>0]-losses[:,p>0].min(axis=0)).max(axis=1)
    elif criterion == 'utility': scores = np.array([exponential_certainty_equivalent(row,risk_aversion,p) for row in losses])
    elif criterion == 'chance':
        feasible = ((losses>threshold)@p) <= epsilon+1e-12
        scores = means
    else: raise ValueError('unknown decision criterion')
    if not feasible.any():
        raise InfeasibleDecision('no candidate satisfies the empirical chance constraint')
    index = int(np.argmin(np.where(feasible,scores,np.inf)))
    return dict(index=index, criterion=criterion, objective=float(scores[index]),
                feasible_candidates=int(feasible.sum()), candidates=len(losses),
                scope='optimal over the supplied finite candidates and scenarios',
                risk=loss_summary(losses[index],alpha,p,threshold))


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


def portfolio_solution(returns, method='min_cvar', weights=None, alpha=0.95, risk_aversion=5.0,
                       cap=1.0, min_return=None, cvar_limit=None, loss_threshold=0.05,
                       epsilon=0.10, grid_resolution=10, risk_free=0.0):
    """All return/risk parameters use the same horizon as the scenario rows."""
    returns=returns_array(returns); m,n=returns.shape
    p=probabilities(weights,m)
    if not np.isfinite(cap) or not 1/n<=cap<=1:
        raise InfeasibleDecision('weight cap must be in [1/assets,1]')
    if not 0<alpha<1 or not np.isfinite(risk_aversion) or risk_aversion<0 or not np.isfinite(risk_free):
        raise ValueError('invalid risk parameters')
    if min_return is not None and not np.isfinite(min_return): raise ValueError('min_return must be finite')
    if cvar_limit is not None and (not np.isfinite(cvar_limit) or method not in ('min_cvar','mean_cvar')):
        raise ValueError('cvar_limit is finite and supported only by CVaR methods')
    mean=p@returns
    centered=returns-mean
    covariance=(centered*p[:,None]).T@centered
    if method=='risk_parity' and np.any(np.diag(covariance)<=1e-16):
        raise InfeasibleDecision('risk parity requires positive scenario variance for every asset')
    if method=='max_sharpe' and (np.trace(covariance)<=1e-16 or np.any((np.diag(covariance)<=1e-16)&(mean>risk_free))):
        raise InfeasibleDecision('Sharpe optimization is undefined for these zero-variance scenarios')
    equal=np.full(n,1/n)
    status='constructed'; optimality='baseline'; objective=None
    if method=='equal_weight': w=equal
    elif method=='chance':
        grid=simplex_grid(n,grid_resolution,cap)
        if min_return is not None: grid=grid[grid@mean>=min_return-1e-10]
        if not len(grid): raise InfeasibleDecision('no grid portfolio meets return target')
        if len(grid)*m>10_000_000: raise ValueError('chance grid/scenario product too large')
        picked=select_decision(-grid@returns.T,'chance',p,alpha,threshold=loss_threshold,epsilon=epsilon)
        w=grid[picked['index']]; objective=picked['objective']
        status='finite_grid'; optimality='best feasible point on the supplied simplex grid, not continuous optimum'
    elif method in ('min_cvar','mean_cvar','robust'):
        if method=='robust':
            # Minimize z with -r_s @ w <= z for every positive-probability scenario.
            active=returns[p>0]
            a=sparse.hstack((-sparse.csr_matrix(active), -np.ones((len(active),1))),format='csr')
            b=np.zeros(len(active)); c=np.r_[np.zeros(n),1.0]
            bounds=[(0,cap)]*n+[(None,None)]
        else:
            # Variables w, eta, u. eta is unrestricted, including negative VaR.
            a=sparse.hstack((-sparse.csr_matrix(returns), -np.ones((m,1)), -sparse.eye(m)),format='csr')
            b=np.zeros(m)
            multiplier=1.0 if method=='min_cvar' else risk_aversion
            c=np.r_[np.zeros(n) if method=='min_cvar' else -mean, multiplier, multiplier*p/(1-alpha)]
            bounds=[(0,cap)]*n+[(None,None)]+[(0,None)]*m
            if cvar_limit is not None:
                row=np.r_[np.zeros(n),1.0,p/(1-alpha)]
                a=sparse.vstack((a,sparse.csr_matrix(row)),format='csr');b=np.r_[b,cvar_limit]
        width=len(c)
        if min_return is not None:
            row=np.r_[-mean,np.zeros(width-n)]
            a=sparse.vstack((a,sparse.csr_matrix(row)),format='csr');b=np.r_[b,-min_return]
        equality=np.r_[np.ones(n),np.zeros(width-n)][None,:]
        solved=linprog(c,A_ub=a,b_ub=b,A_eq=equality,b_eq=[1],bounds=bounds,method='highs')
        if not solved.success:
            raise InfeasibleDecision(f'linear solver status {solved.status}: {solved.message}')
        w=solved.x[:n]; objective=float(solved.fun)
        status='optimal';optimality='global optimum of the finite-scenario linear program, within solver tolerance'
    elif method in ('min_variance','mean_variance','max_sharpe','expected_utility','risk_parity'):
        scale=max(float(np.trace(covariance)),1e-10)
        def objective_fn(w):
            variance=float(w@covariance@w)
            if method=='min_variance': return variance/scale
            if method=='mean_variance': return (risk_aversion*variance-float(mean@w))/max(scale,0.01)
            if method=='max_sharpe': return -float((mean@w-risk_free)/np.sqrt(max(variance,1e-16)))
            if method=='expected_utility': return -float(p@np.log1p(returns@w))
            if variance<1e-16: return 1e6
            contributions=w*(covariance@w)/variance
            return float(np.sum((contributions-1/n)**2))
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1)]
        if min_return is not None: constraints.append(dict(type='ineq',fun=lambda w:float(mean@w-min_return)))
        starts=[equal]
        if method in ('max_sharpe','risk_parity'):
            for j in range(n):
                trial=np.full(n,(1-cap)/max(1,n-1));trial[j]=cap
                starts.append(trial)
        candidates=[]
        for start in starts:
            solved=minimize(objective_fn,start,method='SLSQP',bounds=[(0,cap)]*n,
                            constraints=constraints,options=dict(maxiter=1000,ftol=1e-12))
            if solved.success:
                try:
                    portfolio_weights(solved.x,n,cap)
                    if min_return is not None and mean@solved.x < min_return-1e-7: continue
                    candidates.append(solved)
                except ValueError: pass
        if not candidates: raise InfeasibleDecision('numerical optimization failed or constraints were infeasible')
        solved=min(candidates,key=lambda r:r.fun)
        w=solved.x;objective=float(solved.fun);status='converged'
        optimality='numerical convex solution' if method in ('min_variance','mean_variance','expected_utility') else 'multi-start numerical solution; no global optimality guarantee'
    else: raise ValueError('unknown portfolio method')
    w=portfolio_weights(w,n,cap)
    if min_return is not None and mean@w<min_return-1e-7:
        raise InfeasibleDecision('selected portfolio does not satisfy return target')
    variance=float(w@covariance@w)
    if method in ('risk_parity','max_sharpe') and variance<=1e-16:
        raise InfeasibleDecision('selected zero-variance portfolio has an undefined risk ratio')
    contributions=(w*(covariance@w)/variance).tolist() if variance>1e-16 else None
    risk=loss_summary(-returns@w,alpha,p)
    if cvar_limit is not None and risk['cvar']>cvar_limit+1e-7:
        raise InfeasibleDecision('post-solve CVaR check failed')
    return dict(method=method,weights=w.tolist(),mean_return=float(mean@w),variance=float(w@covariance@w),
                risk=risk,risk_contributions=contributions,
                risk_parity_residual=float(np.max(np.abs(np.array(contributions)-1/n))) if contributions is not None and method=='risk_parity' else None,objective=objective,status=status,optimality=optimality,
                parameters=dict(alpha=alpha,risk_aversion=risk_aversion,cap=cap,min_return=min_return,
                                cvar_limit=cvar_limit,loss_threshold=loss_threshold,epsilon=epsilon,
                                grid_resolution=grid_resolution,risk_free=risk_free))


PORTFOLIO_METHODS=('equal_weight','min_variance','mean_variance','max_sharpe','expected_utility','min_cvar','mean_cvar','robust','chance','risk_parity')
