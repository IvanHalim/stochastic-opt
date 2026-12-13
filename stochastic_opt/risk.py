"""Loss convention: larger is worse; negative losses are gains."""
import numpy as np
from .validation import array, probabilities


def weighted_quantile(losses, alpha, weights=None):
    """Smallest supported loss whose cumulative probability reaches alpha."""
    losses = array(losses, 'losses', 1)
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    p = probabilities(weights,len(losses))
    keep = p > 0
    losses,p = losses[keep],p[keep]
    order = np.argsort(losses,kind='stable')
    sorted_losses, sorted_p = losses[order],p[order]
    if np.all(sorted_p == sorted_p[0]):
        cumulative = np.arange(1, len(p)+1) / len(p)
    else:
        cumulative = np.cumsum(sorted_p, dtype=np.longdouble)
        cumulative /= cumulative[-1]
        # When the CDF touches alpha at working precision, resolve the comparison
        # using the supplied decimal masses. A blanket epsilon would also merge
        # a genuinely higher confidence level with the lower quantile.
        tolerance = len(p)*np.finfo(cumulative.dtype).eps*alpha
        if np.any(np.abs(cumulative-alpha) <= tolerance):
            from fractions import Fraction
            masses = [Fraction(str(float(v))) for v in sorted_p]
            cutoff = Fraction(str(float(alpha))) * sum(masses)
            mass = Fraction(0)
            for loss, increment in zip(sorted_losses, masses):
                mass += increment
                if mass >= cutoff:
                    return float(loss)
    index = min(int(np.searchsorted(cumulative, alpha, side='left')), len(p)-1)
    return float(sorted_losses[index])


def var_cvar(losses, alpha=0.95, weights=None):
    losses = array(losses, 'losses', 1)
    p = probabilities(weights, len(losses))
    keep = p > 0
    losses, p = losses[keep], p[keep]
    value_at_risk = weighted_quantile(losses, alpha, p)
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


def loss_objective(risk, criterion, risk_aversion=1.0):
    """Score a loss_summary in the original cost units (mean-CVaR is additive)."""
    if criterion == 'mean_cvar':
        return float(risk['mean'] + risk_aversion * risk['cvar'])
    if criterion in ('mean', 'cvar', 'worst'):
        return float(risk[criterion])
    raise ValueError('unknown loss objective')
