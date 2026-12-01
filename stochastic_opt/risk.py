"""Loss convention: larger is worse; negative losses are gains."""
import numpy as np
from .validation import array, probabilities


def var_cvar(losses, alpha=0.95, weights=None):
    losses = array(losses, 'losses', 1)
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    p = probabilities(weights,len(losses))
    keep = p > 0
    losses,p = losses[keep],p[keep]
    order = np.argsort(losses,kind='stable')
    sorted_losses, sorted_p = losses[order],p[order]
    index = min(int(np.searchsorted(np.cumsum(sorted_p),alpha,side='left')),len(losses)-1)
    value_at_risk = float(sorted_losses[index])
    # Exactly 1-alpha probability mass, including a fractional boundary atom.
    cvar = value_at_risk + float(np.dot(p,np.maximum(losses-value_at_risk,0)))/(1-alpha)
    return dict(var=value_at_risk, cvar=cvar, alpha=alpha)


def loss_summary(losses, alpha=0.95, weights=None, threshold=0.0):
    losses = array(losses,'losses',1)
    if not np.isfinite(threshold):raise ValueError('threshold must be finite')
    p = probabilities(weights,len(losses))
    mean = float(p@losses)
    tail = var_cvar(losses,alpha,p)
    return dict(mean=mean, stdev=float(np.sqrt(p@((losses-mean)**2))),
                worst=float(losses[p>0].max()), probability_exceedance=float(p@(losses>threshold)),
                threshold=float(threshold), scenarios=len(losses), **tail)


def exponential_certainty_equivalent(losses, aversion=0.01, weights=None):
    from scipy.special import logsumexp
    losses = array(losses,'losses',1)
    p = probabilities(weights,len(losses))
    if not np.isfinite(aversion) or aversion < 0:
        raise ValueError('risk aversion must be finite and nonnegative')
    if aversion == 0:
        return float(p@losses)
    keep = p > 0
    return float(logsumexp(aversion*losses[keep],b=p[keep])/aversion)


def empirical_violation(losses, threshold, weights=None):
    losses = array(losses,'losses',1)
    if not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    return float(probabilities(weights,len(losses))@(losses>threshold))
