#!/usr/bin/env bash
# All figures (simulation and real data), written to figures/ (PDF and PNG).
# The first run computes the rollouts behind Figs. 1, 3 and 4 (about a minute) and caches them in results/fig_rollouts.npz.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
python3 figures/make_figs.py
python3 figures/make_fig_real.py
