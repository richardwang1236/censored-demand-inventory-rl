"""Intermittent demand model: D = B * Z, B ~ Bernoulli(q), Z ~ 1 + NegBin(mean mu-1, dispersion r)."""
import numpy as np
from scipy.stats import nbinom
from functools import lru_cache

DMAX = 120  # truncation of daily demand support


def _nb_params(mu, r):
    m = np.maximum(np.asarray(mu, float) - 1.0, 1e-9)
    return r, r / (r + m)


def daily_pmf(q, mu, r=2.0, dmax=DMAX):
    """P(D = d) for d = 0..dmax."""
    n, pnb = _nb_params(mu, r)
    pz = nbinom.pmf(np.arange(dmax), n, pnb)  # Z-1 = 0..dmax-1  -> Z = 1..dmax
    pmf = np.zeros(dmax + 1)
    pmf[0] = 1.0 - q
    pmf[1:] = q * pz
    pmf[-1] += max(0.0, 1.0 - pmf.sum())  # dump tail mass in last bin
    return pmf


def sample_demand(rng, q, mu, r, size):
    n, pnb = _nb_params(mu, r)
    b = rng.random(size) < q
    z = 1 + rng.negative_binomial(n, pnb, size=size)
    return (b * z).astype(np.int64)


def convolve_pmf(pmf, k, lmax=None):
    """pmf of the sum of k iid draws, truncated to lmax."""
    out = pmf.copy()
    for _ in range(k - 1):
        out = np.convolve(out, pmf)
    if lmax is not None and len(out) > lmax + 1:
        tail = out[lmax + 1:].sum()
        out = out[:lmax + 1].copy()
        out[-1] += tail
    return out


def lead_time_pmf(q, mu, r, L, dmax=DMAX, lmax=250):
    """pmf of total demand over L+1 days (today through the day the order arrives)."""
    return convolve_pmf(daily_pmf(q, mu, r, dmax), L + 1, lmax)


def quantile_from_pmf(pmf, frac):
    cdf = np.cumsum(pmf)
    return int(np.searchsorted(cdf, frac - 1e-12))


@lru_cache(maxsize=200000)
def quantile_S(q, mu, r, L, frac):
    """Base-stock level: frac-quantile of (L+1)-day demand. q, mu rounded by caller for caching."""
    return quantile_from_pmf(lead_time_pmf(q, mu, r, L), frac)
