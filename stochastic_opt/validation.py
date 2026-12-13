"""Central input contracts: failures are explicit, never silently repaired."""
import numpy as np


def positive_int(value, name, low=1, high=1_000_000):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def array(value, name, ndim=None):
    out = np.asarray(value, dtype=float)
    if not out.size or not np.all(np.isfinite(out)) or (ndim is not None and out.ndim != ndim):
        raise ValueError(f"{name} must be a nonempty finite {ndim or 'numeric'}-dimensional array")
    return out


def probabilities(weights, n):
    if weights is None:
        return np.full(n, 1/n)
    p = array(weights, 'probabilities', 1)
    import math
    if len(p) != n or np.any(p < 0) or np.any(p > 1+1e-10):
        raise ValueError('probabilities must be nonnegative, sum to one and match scenarios')
    total = n*p[0] if np.all(p == p[0]) else math.fsum(p)
    if abs(total-1) > 1e-10:
        raise ValueError('probabilities must sum to one')
    return p if total == 1 else p/total


def covariance_root(covariance):
    covariance = array(covariance, 'covariance', 2)
    if covariance.shape[0] != covariance.shape[1] or not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-9):
        raise ValueError('covariance must be square and symmetric')
    values, vectors = np.linalg.eigh(covariance)
    tolerance = 1e-10*max(float(np.max(np.abs(values))), 1e-12)
    if values.min() < -tolerance:
        raise ValueError('covariance must be positive semidefinite')
    return vectors @ np.diag(np.sqrt(np.maximum(values, 0)))


def returns_array(returns):
    returns = array(returns, 'simple returns', 2)
    if returns.shape[0] < 2 or returns.shape[1] > 20 or np.any(returns <= -1):
        raise ValueError('need at least two observations, at most 20 assets and simple returns > -1')
    return returns


def portfolio_weights(weights, n, cap=1.0):
    w = array(weights, 'weights', 1)
    if len(w) != n or np.any(w < -1e-8) or np.any(w > cap+1e-8) or abs(w.sum()-1) > 1e-7:
        raise ValueError('weights must be long-only, sum to one and respect the cap')
    return w
