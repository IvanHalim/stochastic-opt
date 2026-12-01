"""Brownian motion, exact GBM/OU transitions, and scalar Euler–Maruyama."""
import numpy as np
from .validation import array, covariance_root, positive_int, returns_array


def simulation_shape(paths, steps, dt, dimensions=1):
    positive_int(paths, 'paths', high=100000)
    positive_int(steps, 'steps', high=10000)
    if paths*(steps+1)*dimensions > 10_000_000:
        raise ValueError('simulation capped at ten million stored values')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive and finite')


def brownian_paths(paths=1000, steps=100, dt=0.01, seed=0):
    simulation_shape(paths, steps, dt)
    increments = np.random.default_rng(seed).normal(0, np.sqrt(dt), (paths, steps))
    return np.column_stack((np.zeros(paths), np.cumsum(increments, axis=1)))


def gbm_paths(initial, drift, covariance, paths=1000, steps=21, dt=1/252, seed=0):
    initial, drift = array(initial, 'initial prices', 1), array(drift, 'arithmetic drift', 1)
    root = covariance_root(covariance)
    n = len(initial)
    if len(drift) != n or root.shape != (n,n) or np.any(initial <= 0):
        raise ValueError('positive initial prices, drift and covariance dimensions must agree')
    simulation_shape(paths, steps, dt, n)
    noise = np.random.default_rng(seed).normal(size=(paths, steps, n)) @ root.T
    log_increments = (drift-0.5*np.diag(covariance))*dt + noise*np.sqrt(dt)
    logs = np.concatenate((np.zeros((paths,1,n)), np.cumsum(log_increments, axis=1)), axis=1)
    with np.errstate(over='ignore', under='ignore'):
        values = initial * np.exp(logs)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError('GBM parameters overflowed/underflowed; use a smaller horizon or scale')
    return values


def ou_paths(initial=0.0, mean=0.0, theta=1.0, sigma=0.2, paths=1000, steps=100, dt=0.01, seed=0):
    simulation_shape(paths, steps, dt)
    if not all(np.isfinite(x) for x in [initial, mean, theta, sigma]) or theta < 0 or sigma < 0:
        raise ValueError('OU parameters must be finite; theta and sigma nonnegative')
    decay = np.exp(-theta*dt)
    variance = sigma**2*dt if theta == 0 else sigma**2*(-np.expm1(-2*theta*dt))/(2*theta)
    noise = np.random.default_rng(seed).normal(size=(paths, steps))
    out = np.empty((paths,steps+1)); out[:,0] = initial
    for t in range(steps):
        out[:,t+1] = mean+(out[:,t]-mean)*decay+np.sqrt(variance)*noise[:,t]
    return out


def euler_maruyama(drift, diffusion, initial=1.0, paths=1000, steps=100, dt=0.01, seed=0):
    simulation_shape(paths, steps, dt)
    if not np.isfinite(initial):
        raise ValueError('initial state must be finite')
    rng = np.random.default_rng(seed)
    out = np.empty((paths,steps+1)); out[:,0] = initial
    for t in range(steps):
        state = out[:,t]
        out[:,t+1] = state + np.asarray(drift(t*dt,state))*dt + np.asarray(diffusion(t*dt,state))*rng.normal(size=paths)*np.sqrt(dt)
    if not np.all(np.isfinite(out)):
        raise ValueError('Euler scheme diverged; change model or step size')
    return out


def calibrate_gbm(returns, periods_per_year=252, shrinkage=0.1):
    returns = returns_array(returns)
    positive_int(periods_per_year, 'periods per year')
    if not 0 <= shrinkage <= 1:
        raise ValueError('shrinkage must be in [0,1]')
    logs = np.log1p(returns)
    covariance = np.atleast_2d(np.cov(logs, rowvar=False, ddof=1))*periods_per_year
    covariance = (1-shrinkage)*covariance + shrinkage*np.diag(np.diag(covariance))
    covariance_root(covariance)
    drift = logs.mean(axis=0)*periods_per_year + 0.5*np.diag(covariance)
    return dict(drift=drift, covariance=covariance, observations=len(returns),
                periods_per_year=periods_per_year, shrinkage=shrinkage)
