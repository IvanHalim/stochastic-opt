"""Explicit distributions and independent local random streams."""
import numpy as np
from .validation import positive_int


def sample_distribution(kind, size=1000, seed=0, **parameters):
    allowed={'normal':{'loc','scale'},'lognormal':{'mean','sigma'},'poisson':{'rate'},'student_t':{'df'}}
    if kind not in allowed or set(parameters)-allowed[kind]:
        raise ValueError('unknown distribution or parameter name')
    positive_int(size, 'sample count')
    rng = np.random.default_rng(seed)
    if kind == 'normal':
        loc, scale = parameters.get('loc', 0.0), parameters.get('scale', 1.0)
        if not np.isfinite(loc) or not np.isfinite(scale) or scale < 0:
            raise ValueError('normal location must be finite and scale nonnegative')
        return rng.normal(loc, scale, size)
    if kind == 'lognormal':
        mean, sigma = parameters.get('mean', 0.0), parameters.get('sigma', 1.0)
        if not np.isfinite(mean) or not np.isfinite(sigma) or sigma < 0:
            raise ValueError('lognormal mean must be finite and sigma nonnegative')
        values = rng.lognormal(mean, sigma, size)
    elif kind == 'poisson':
        rate = parameters.get('rate', 5.0)
        if not np.isfinite(rate) or not 0 <= rate <= 1e9:
            raise ValueError('Poisson rate must be finite and between 0 and 1e9')
        return rng.poisson(rate, size).astype(float)
    elif kind == 'student_t':
        df = parameters.get('df', 5.0)
        if not np.isfinite(df) or df <= 0:
            raise ValueError('degrees of freedom must be positive and finite')
        values = rng.standard_t(df, size)
    else:
        raise ValueError('supported distributions: normal, lognormal, poisson, student_t')
    if not np.all(np.isfinite(values)):
        raise ValueError('distribution parameters caused nonfinite samples')
    return values
