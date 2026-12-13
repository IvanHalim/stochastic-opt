"""Scenarios, resampling, and Monte Carlo precision diagnostics."""
import numpy as np
from scipy.stats import norm, t as student_t
from .validation import array, positive_int, returns_array
from .processes import calibrate_gbm, gbm_paths


def monte_carlo_mean(samples, confidence=0.95):
    samples = array(samples, 'samples', 1)
    if len(samples) < 2 or not 0 < confidence < 1:
        raise ValueError('need two samples and confidence in (0,1)')
    mean = float(samples.mean())
    se = float(samples.std(ddof=1)/np.sqrt(len(samples)))
    half = float(student_t.ppf((1+confidence)/2,len(samples)-1)*se)
    return dict(mean=mean, standard_error=se, interval=[mean-half,mean+half],
                confidence=confidence, assumptions='IID samples; Student-t interval is exact for normal means and approximate otherwise')


def wilson_interval(successes, trials, confidence=0.95):
    positive_int(trials, 'trials')
    positive_int(successes, 'successes', low=0, high=trials)
    if not 0 < confidence < 1:
        raise ValueError('confidence must be in (0,1)')
    z = float(norm.ppf((1+confidence)/2)); p = successes/trials
    denominator = 1+z*z/trials
    center = (p+z*z/(2*trials))/denominator
    half = z*np.sqrt(p*(1-p)/trials+z*z/(4*trials*trials))/denominator
    return [max(0.0,float(center-half)), min(1.0,float(center+half))]


def block_bootstrap(returns, scenarios=500, horizon=21, block_size=5, seed=0):
    returns = returns_array(returns)
    positive_int(scenarios, 'scenarios', high=100000)
    positive_int(horizon, 'horizon', high=1000)
    positive_int(block_size, 'block size', high=len(returns))
    if scenarios*horizon*returns.shape[1] > 10_000_000:
        raise ValueError('bootstrap capped at ten million values')
    rng = np.random.default_rng(seed)
    full, remainder = divmod(horizon, block_size)
    starts = rng.integers(0,len(returns)-block_size+1,size=(scenarios,full))
    indices = (starts[:,:,None]+np.arange(block_size)).reshape(scenarios,full*block_size)
    if remainder:
        # A shorter final block can start later in history than a full block.
        last = rng.integers(0,len(returns)-remainder+1,size=(scenarios,1))
        indices = np.hstack((indices,last+np.arange(remainder)))
    # Resample whole rows together to retain cross-asset co-movement.
    selected = returns[indices]
    terminal = np.expm1(np.log1p(selected).sum(axis=1))
    if not np.all(np.isfinite(terminal)) or np.any(terminal <= -1):
        raise ValueError('compounded bootstrap returns overflowed or underflowed')
    return terminal


def return_scenarios(returns, scenarios=500, horizon=21, seed=0, method='bootstrap', periods_per_year=252):
    if method == 'bootstrap':
        return block_bootstrap(returns, scenarios, horizon, min(5,len(returns)), seed)
    if method != 'gbm':
        raise ValueError('scenario method must be bootstrap or gbm')
    model = calibrate_gbm(returns, periods_per_year)
    paths = gbm_paths(np.ones(np.asarray(returns).shape[1]), model['drift'], model['covariance'], scenarios, horizon, 1/periods_per_year, seed)
    return paths[:,-1,:]-1


def paired_difference(loss_a, loss_b):
    a,b = array(loss_a,'loss A',1),array(loss_b,'loss B',1)
    if a.shape != b.shape:
        raise ValueError('paired losses must use the same scenarios')
    result = monte_carlo_mean(a-b)
    result['interpretation'] = 'negative favors A; pair only matching independent scenarios'
    return result
