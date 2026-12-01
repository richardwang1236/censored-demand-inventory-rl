"""Freeze the 2010-only artifacts and summarize the 2011 and calibrated-simulator tests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from env import Cfg
from experiment_stats import BOOTSTRAP_REPS, BOOTSTRAP_SEED, paired_cost_gap, sku_bootstrap


DATA = Path("real/strict")
CALIBRATION = DATA / "calibration"
RESULTS = Path("results/real_strict")
REFERENCE = "Bayes-capped"


def read_json(path):
    with path.open() as f:
        return json.load(f)


def write_json(path, value):
    with path.open("w") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_test():
    if (DATA / "models" / ".training-incomplete").exists():
        raise ValueError("The most recent PPO training run did not finish")
    cfg = read_json(CALIBRATION / "cfg_real.json")
    rules = read_json(RESULTS / "rules.json")
    if rules["cfg"] != cfg or Path(rules["traces"]) != CALIBRATION / "traces.npz":
        raise ValueError("The saved rules did not use this 2010-only calibration")
    files = [CALIBRATION / name for name in ("cfg_real.json", "series.npz", "traces.npz")]
    files.append(RESULTS / "rules.json")
    scores = {}
    for seed in range(1, 7):
        run = DATA / "models" / f"ppo_s{seed}"
        metadata = read_json(run.with_suffix(".json"))
        args = metadata["args"]
        rule_params = [args[k] for k in ("kappa", "ell", "delta", "cmult")]
        if (metadata["cfg"] != cfg or args["seed"] != seed or args["steps"] != 4_000_000
                or Path(args["val_traces"]) != CALIBRATION / "traces.npz"
                or rule_params != rules["selected"]["capped"] or not metadata["val_trace"]):
            raise ValueError(f"PPO seed {seed} did not use the frozen 2010 protocol")
        scores[seed] = metadata["ckpt_val"]
        files.extend([run.with_suffix(".json"), run.with_suffix(".npz"), run.with_name(run.name + "_final.npz")])

    with np.load(CALIBRATION / "series.npz") as calibration, np.load(CALIBRATION / "traces.npz") as validation:
        if "D2011" in calibration.files or "test_D" in validation.files:
            raise ValueError("The calibration and validation archives must contain only pre-cutoff data")
        val_demand = validation["val_D"]
        sku_codes = calibration["codes"]
        np.testing.assert_array_equal(val_demand, calibration["D2010"][:, :cfg["T"]])
    write_json(RESULTS / "frozen_2010.json", {
        "cutoff_exclusive": "2011-01-01",
        "sha256": {str(path): sha256(path) for path in files},
        "validation_costs": scores,
        "single_seed": min(scores, key=scores.get),
    })
    # Open the 2011 outcomes only after fixing the rule, weights and seed.
    with np.load(DATA / "series.npz") as combined:
        np.testing.assert_array_equal(sku_codes, combined["codes"])
        test_demand = combined["D2011"]
        np.testing.assert_equal(test_demand.shape, (len(sku_codes), cfg["T"]))
        np.savez(DATA / "evaluation_traces.npz", val_D=val_demand, test_D=test_demand)


def summarize_test(tag, runs_per_sku, demand=None):
    test = read_json(RESULTS / f"{tag}.json")
    with np.load(RESULTS / f"{tag}.npz") as archive:
        reference = archive[f"{REFERENCE}__cost"]
        clusters = len(reference) // runs_per_sku
        draws = sku_bootstrap(clusters)
        output, data = {}, {}
        active = None if demand is None else demand.sum(axis=1) > 0
        for row in test["rows"]:
            name = row["name"]
            data[name] = {key: archive[f"{name}__{key}"] for key in ("cost", "hold", "lost", "fill", "inv")}
            costs = data[name]["cost"]
            np.testing.assert_allclose(costs, data[name]["hold"] + data[name]["lost"])
            np.testing.assert_allclose(costs.mean(), row["cost"])
            metrics = {key: float(values.mean()) for key, values in data[name].items()}
            if active is not None:
                metrics.pop("fill")
                metrics["fill_positive_demand"] = float(data[name]["fill"][active].mean()) if active.any() else None
                metrics["mean_cost_positive_demand"] = float(costs[active].mean()) if active.any() else None
                metrics["mean_cost_zero_demand"] = float(costs[~active].mean()) if (~active).any() else None
            if name != REFERENCE:
                metrics["cost_gap"] = paired_cost_gap(reference, costs, draws, runs_per_sku)
            output[name] = metrics
    path = test["seed_spread"]["RL-PPO"]["paths"][0]
    return output, data, int(Path(path).name.removeprefix("ppo_s"))


def summarize():
    selection = read_json(DATA / "selection.json")
    rules = read_json(RESULTS / "rules.json")
    freeze = read_json(RESULTS / "frozen_2010.json")
    for file, expected in freeze["sha256"].items():
        if sha256(Path(file)) != expected:
            raise ValueError(f"Frozen artifact changed during evaluation: {file}")

    with np.load(DATA / "series.npz") as series:
        codes = series["codes"]
        cfg = Cfg(**rules["cfg"])
        demand = series["D2011"][:, cfg.warmup:cfg.T]
    replay, per_sku, replay_seed = summarize_test("replay", 1, demand)
    calibrated, _, simulator_seed = summarize_test("calibrated_sim", 4)
    if replay_seed != simulator_seed or replay_seed != freeze["single_seed"]:
        raise ValueError("Replay and calibrated simulation must use the same 2010-selected seed")
    ablation = read_json(RESULTS / "replenishment_ablation.json")
    ablation_rows = {row["name"]: row["cost"] for row in ablation["rows"]}
    np.testing.assert_allclose(ablation_rows["Bayes-capped (all three)"], replay[REFERENCE]["cost"])
    np.testing.assert_allclose(ablation_rows["Bayes-HMM"], replay["Bayes-HMM"]["cost"])

    summary = {
        "selection": selection,
        "calibration": rules["cfg"],
        "selected_rules": rules["selected"],
        "single_ppo_seed": replay_seed,
        "n_zero_scored_replay_skus": int((demand.sum(axis=1) == 0).sum()),
        "bootstrap": {"unit": "SKU", "draws": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "replay": replay,
        "calibrated_sim": calibrated,
        "replenishment_ablation": ablation["rows"],
    }
    write_json(RESULTS / "summary.json", summary)
    with (RESULTS / "per_sku_2011.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sku", "policy", "scored_demand", "daily_cost", "holding_cost", "lost_sales_cost", "fill_rate"])
        for policy, metrics in per_sku.items():
            for index, code in enumerate(codes):
                volume = demand[index].sum()
                writer.writerow([code, policy, volume, metrics["cost"][index], metrics["hold"][index],
                                 metrics["lost"][index], metrics["fill"][index] if volume else ""])
    for name, metrics in replay.items():
        print(f"{name}: {metrics['cost']:.4f} {metrics.get('cost_gap', '')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare-test", "summarize"])
    if parser.parse_args().stage == "prepare-test":
        prepare_test()
    else:
        summarize()
