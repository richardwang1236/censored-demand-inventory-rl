#!/usr/bin/env bash
# Main simulated experiment: Table 1 (simulation columns), Table 2 (simulation) and the PPO behaviour analysis
# (Figure 3 of the README).
#
# Usage: scripts/run_simulation.sh [n_parallel_training_jobs]      (default 6)
#
# The trained PPO weights are included in models/, so by default this only re-evaluates them (about 10 minutes on
# one core, plus about a minute to build the cost tables the first time). Delete models/S1_cap_s*.npz to retrain:
# each seed takes about 20 CPU-minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
JOBS="${1:-6}"
CFG='{"seasons": "60-120,240-300", "p_ns": 0.0033333333333333335, "p_sn": 0.04, "p_ns_in": 0.125}'
# residual PPO on top of Bayes-capped with the rule parameters tuned on validation (kappa 0.75, 10-day look-ahead,
# no shift, cap 1.0 x expected daily demand); BC warm start; input-driven critic (priv 2); desynchronized starts
PPO="--residual 8 --base capped --kappa 0.75 --ell 10 --delta 0 --cmult 1.0 --bc 1000 --bc_smooth 1.5 --lr 3e-4 \
     --clip 0.2 --ent 0.005 --gamma 0.99 --priv 2 --desync 1 --comp 0 --hidden 64 --steps 4000000 --ckpt 0"
mkdir -p models results logs

echo "== 1. cost tables (cached in tables/)"
python3 -c "import json; from env import *; c = Cfg(**json.loads('$CFG')); Tables(c, Grids(c))"

echo "== 2. residual PPO, 6 seeds (skipped when models/S1_cap_s<seed>.npz exists)"
running=0
for s in 1 2 3 4 5 6; do
  if [ ! -f "models/S1_cap_s$s.npz" ]; then
    echo "   training seed $s (log: models/S1_cap_s$s.log)"
    python3 train.py --cfg "$CFG" $PPO --seed "$s" --out "models/S1_cap_s$s" > "models/S1_cap_s$s.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
  fi
done
wait

echo "== 3. tune the rules on 100 validation item-years, test everything on 200 test item-years"
M=""; E=""
for s in 1 2 3 4 5 6; do M="$M models/S1_cap_s$s:RL-PPO"; E="$E,models/S1_cap_s$s"; done
python3 evaluate.py --cfg "$CFG" --tag S1 --models $M --ensembles "RL-PPO-ensemble=${E#,}" | tee logs/S1.log

echo "== 4. ablation of Bayes-capped (Table 2) and what the PPO ensemble learned"
python3 ablate_capped.py sim | tee logs/ablation_sim.log
python3 analyze_rl.py "$CFG" "${E#,}" results/S1_rl_behaviour.json > logs/S1_rl_behaviour.log
echo "done: results/S1.json, results/ablation_sim.json, results/S1_rl_behaviour.json"
