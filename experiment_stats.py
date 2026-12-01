"""Paired uncertainty estimates for the inventory experiments."""

import numpy as np


BOOTSTRAP_SEED = 20261130
BOOTSTRAP_REPS = 10_000


def sku_bootstrap(n_sku):
    """Draw SKU indices with replacement, pairing policies within each draw."""
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n_sku, size=(BOOTSTRAP_REPS, n_sku))


def paired_cost_gap(reference, comparison, sample, runs_per_sku=1):
    """Return the relative mean cost change and 95% percentile interval.

    Rows for the same SKU must be contiguous in both policy arrays. Average
    those replicates before resampling so four demand paths do not count as
    four independent SKUs.
    """
    reference = reference.reshape(-1, runs_per_sku).mean(axis=1)
    comparison = comparison.reshape(-1, runs_per_sku).mean(axis=1)
    boot_reference = reference[sample].mean(axis=1)
    boot_gap = 100 * (comparison[sample].mean(axis=1) - boot_reference) / boot_reference
    lower, upper = np.quantile(boot_gap, [0.025, 0.975])
    return {
        "percent": float(100 * (comparison.mean() - reference.mean()) / reference.mean()),
        "ci95_percent": [float(lower), float(upper)],
    }
