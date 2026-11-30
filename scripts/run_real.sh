#!/usr/bin/env bash
# Real-data experiment (UCI Online Retail II): Table 1 (real-data and calibrated-simulator columns), Table 2 (real data).
#
# Usage: scripts/run_real.sh [path/to/online_retail_ii.zip] [n_parallel_training_jobs]
#
# Pipeline: select seasonal, intermittent items and build daily demand (real_data.py) -> fit the simulator's demand
# model to 2010 by EM (calibrate.py) -> tune the rules on the 2010 traces -> train residual PPO in the calibrated
# simulator, choosing checkpoints on the 2010 traces -> test on the 2011 traces (trace-driven: the real daily demand
# is replayed and the policies only see censored sales) and, as a diagnostic, on the calibrated simulator.
#
# The processed data (real/) and the trained weights (models/REAL_s*) are included, so the raw file is only needed
# to rebuild real/ from scratch (delete real/ first) and training only runs for missing weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
SRC="${1:-}"; JOBS="${2:-6}"
mkdir -p real models results logs

echo "== 1. item selection and daily demand"
if [ ! -f real/series.npz ]; then
  if [ -z "$SRC" ]; then echo "real/series.npz is missing: pass the path of online_retail_ii.zip (UCI)"; exit 1; fi
  python3 real_data.py --src "$SRC" --out real | tee logs/real_data.log
fi

echo "== 2. calibration on 2010 (EM)"
if [ ! -f real/cfg_real.json ] || [ ! -f real/traces.npz ]; then
  python3 calibrate.py --dir real | tee logs/calibrate.log
fi
CFG=$(python3 -c "import json; print(json.dumps(json.load(open('real/cfg_real.json'))))")
python3 -c "import json; from env import *; c = Cfg(**json.loads('$CFG')); Tables(c, Grids(c))"

echo "== 3. tune the rules on the 2010 traces"
python3 evaluate.py --cfg "$CFG" --traces real/traces.npz --tag REAL_rules | tee logs/REAL_rules.log
SEL=$(python3 -c "import json; print(json.dumps(json.load(open('results/REAL_rules.json'))['selected']))")
read -r K L DL CM <<< "$(python3 -c "import json; print(*json.load(open('results/REAL_rules.json'))['selected']['capped'])")"

echo "== 4. residual PPO in the calibrated simulator, 6 seeds (skipped when models/REAL_s<seed>.npz exists)"
PPO="--residual 8 --base capped --kappa $K --ell $L --delta $DL --cmult $CM --bc 1000 --bc_smooth 1.5 --lr 3e-4 \
     --clip 0.2 --ent 0.005 --gamma 0.99 --priv 2 --desync 1 --comp 0 --hidden 64 --steps 4000000 \
     --ckpt 1 --val_traces real/traces.npz"
running=0
for s in 1 2 3 4 5 6; do
  if [ ! -f "models/REAL_s$s.npz" ]; then
    echo "   training seed $s (log: models/REAL_s$s.log)"
    python3 train.py --cfg "$CFG" $PPO --seed "$s" --out "models/REAL_s$s" > "models/REAL_s$s.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
  fi
done
wait
M=""; E=""; EF=""
for s in 1 2 3 4 5 6; do
  cp "models/REAL_s$s.json" "models/REAL_s${s}_final.json"
  M="$M models/REAL_s$s:RL-PPO"; E="$E,models/REAL_s$s"; EF="$EF,models/REAL_s${s}_final"
done

echo "== 5. test on the 2011 traces (REAL) and on the calibrated simulator (REALsim)"
python3 evaluate.py --cfg "$CFG" --traces real/traces.npz --tag REAL --fixed_rules "$SEL" --models $M \
  --ensembles "RL-PPO-ensemble=${E#,}" "RL-PPO-final-ensemble=${EF#,}" | tee logs/REAL.log
python3 evaluate.py --cfg "$CFG" --tag REALsim --fixed_rules "$SEL" --models $M \
  --ensembles "RL-PPO-ensemble=${E#,}" "RL-PPO-final-ensemble=${EF#,}" | tee logs/REALsim.log

echo "== 6. ablation of Bayes-capped on the 2011 traces (Table 2)"
python3 ablate_capped.py real | tee logs/ablation_real.log
echo "done: results/REAL_rules.json, results/REAL.json, results/REALsim.json, results/ablation_real.json"
