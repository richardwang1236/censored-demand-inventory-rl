#!/usr/bin/env bash
# Run the 2010-only fit and tuning, six new PPO runs, then the 2011 test.
# Usage: bash scripts/run_real_strict.sh all path/to/online_retail_II.xlsx
# Stages can also run separately: prepare <input>, train, evaluate.
set -euo pipefail
stage="${1:-all}"
source_file="${2:-}"
case "$source_file" in
    ""|/*) ;;
    *) source_file="$PWD/$source_file" ;;
esac
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

data=real/strict
fit="$data/calibration"
out=results/real_strict
logs=logs/real_strict
models="$data/models"
mkdir -p "$data" "$out" "$logs" "$models"

case "$stage" in
    all|prepare|train|evaluate) ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac

if [[ "$stage" == prepare || "$stage" == all ]]; then
    if [[ ! -f "$source_file" ]]; then
        printf 'Supply the raw UCI file as the second argument.\n' >&2
        exit 2
    fi
    # A fresh calibration invalidates any old PPO artifacts until training succeeds.
    touch "$models/.training-incomplete"
    python3 real_data.py --src "$source_file" --out "$data" --strict-time-split | tee "$logs/preprocessing.log"
    python3 calibrate.py --dir "$fit" --horizon 343 | tee "$logs/calibrate.log"
    cfg=$(cat "$fit/cfg_real.json")
    python3 evaluate.py --cfg "$cfg" --traces "$fit/traces.npz" --tag real_strict/rules --tune-only | tee "$logs/tune.log"
fi

if [[ "$stage" == train || "$stage" == all ]]; then
    cfg=$(cat "$fit/cfg_real.json")
    read -r kappa lookahead shift cap < <(python3 -c \
        'import json, sys; print(*json.load(open(sys.argv[1]))["selected"]["capped"])' "$out/rules.json")
    touch "$models/.training-incomplete"
    pids=()
    for seed in 1 2 3 4 5 6; do
        python3 train.py --cfg "$cfg" --residual 8 --base capped \
            --kappa "$kappa" --ell "$lookahead" --delta "$shift" --cmult "$cap" \
            --bc 1000 --bc_smooth 1.5 --lr 3e-4 --clip 0.2 --ent 0.005 --gamma 0.99 \
            --priv 2 --desync 1 --comp 0 --hidden 64 --steps 4000000 --ckpt 1 \
            --val_traces "$fit/traces.npz" --seed "$seed" --out "$models/ppo_s$seed" \
            > "$logs/ppo_s$seed.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        printf 'PPO training failed. See %s/ppo_s*.log.\n' "$logs" >&2
        exit 1
    fi
    rm -f "$models/.training-incomplete"
fi

if [[ "$stage" == evaluate || "$stage" == all ]]; then
    cfg=$(cat "$fit/cfg_real.json")
    selected=$(python3 -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1]))["selected"]))' "$out/rules.json")
    python3 real_strict_analysis.py prepare-test
    model_args=()
    champion_paths=()
    final_paths=()
    for seed in 1 2 3 4 5 6; do
        run="$models/ppo_s$seed"
        model_args+=("$run:RL-PPO")
        champion_paths+=("$run")
        final_paths+=("${run}_final")
        cp "$run.json" "${run}_final.json"
    done
    champions=$(IFS=,; printf '%s' "${champion_paths[*]}")
    finals=$(IFS=,; printf '%s' "${final_paths[*]}")
    python3 evaluate.py --cfg "$cfg" --traces "$data/evaluation_traces.npz" --tag real_strict/replay \
        --fixed_rules "$selected" --models "${model_args[@]}" \
        --ensembles "RL-PPO-ensemble=$champions" "RL-PPO-final-ensemble=$finals" | tee "$logs/replay.log"
    python3 evaluate.py --cfg "$cfg" --validation-traces "$fit/traces.npz" --tag real_strict/calibrated_sim \
        --fixed_rules "$selected" --models "${model_args[@]}" \
        --ensembles "RL-PPO-ensemble=$champions" | tee "$logs/calibrated_sim.log"
    python3 ablate_capped.py real --rules "$out/rules.json" --traces "$data/evaluation_traces.npz" \
        --out "$out/replenishment_ablation.json" | tee "$logs/replenishment_ablation.log"
    python3 real_strict_analysis.py summarize
    python3 figures/make_fig_real.py --data-dir "$data" --calibration-dir "$fit" --out-dir "$out"
fi
