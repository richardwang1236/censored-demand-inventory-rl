"""Compare censored and exact-sale updates in the tuned Bayes-capped rule."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy

from env import BayesCapped, Cfg, Env2, Grids, Tables, make_sequences, run_episodes
from experiment_stats import BOOTSTRAP_REPS, BOOTSTRAP_SEED, paired_cost_gap, sku_bootstrap


ROOT = Path(__file__).resolve().parent
N_SKU = 50
RUNS_PER_SKU = 4
TEST_SEED = 202


class RecordingEnv(Env2):
    """Log the demand forecast at the start of the day, before seeing sales."""

    def reset(self, *args, **kwargs):
        self.forecast = np.empty((self.n, self.c.T))
        return super().reset(*args, **kwargs)

    def step(self, target):
        self.forecast[:, self.t] = (self.post * self.g.mean_b).sum(axis=(1, 2))
        return super().step(target)


def check_likelihood(cfg, grid, tables):
    on_hand = np.array([4, 4, 0])
    sales = np.array([3, 4, 0])
    for exact in (False, True):
        env = Env2(cfg, grid, tables, len(sales), np.random.default_rng(7),
                   exact_stockout_sales=exact)
        env.reset()
        expected = env.post.copy()
        expected[0] *= grid.pmf_b[:, :, 3]
        expected[1] *= grid.pmf_b[:, :, 4] if exact else grid.pmf_b[:, :, 4:].sum(2)
        expected /= expected.sum(axis=(1, 2), keepdims=True)
        env._belief_update(on_hand, sales)
        np.testing.assert_allclose(env.post, expected, rtol=1e-12, atol=1e-14)


def check_paired_paths(censored, exact, demand):
    for traj in (censored, exact):
        np.testing.assert_array_equal(traj["demand"], demand)
        np.testing.assert_array_equal(traj["sales"] + traj["lost"], demand)

    positive_inventory_sellout = ~(censored["so"].astype(bool) | censored["full"].astype(bool))
    # Apply the likelihood after selling, so the first sellout day itself must also match.
    before_update = np.cumsum(positive_inventory_sellout, axis=1) == positive_inventory_sellout
    for key in ("S", "sales", "cost", "qty"):
        np.testing.assert_array_equal(censored[key][before_update], exact[key][before_update])


def plot_forecasts(out_dir, cfg, truth, forecasts):
    fig, ax = plt.subplots(figsize=(7, 2.65), layout="constrained")
    day = np.arange(cfg.warmup, cfg.T)
    season = cfg.in_season(day)
    starts = np.flatnonzero(np.diff(season, prepend=False).astype(bool) & season)
    ends = np.flatnonzero(np.diff(season, append=False).astype(bool) & season)
    for start, end in zip(starts, ends):
        ax.axvspan(day[start], day[end] + 1, color="#cedced", alpha=0.55, linewidth=0)

    ax.plot(day, truth[:, day].mean(axis=0), color="#242424", linewidth=1.5,
            label="Simulator conditional mean")
    ax.plot(day, forecasts["censored"][:, day].mean(axis=0), color="#1363a6", linewidth=1.8,
            label="Censored likelihood")
    ax.plot(day, forecasts["exact_sale"][:, day].mean(axis=0), color="#b75018",
            linestyle="--", linewidth=1.8, label="Sales as exact demand")
    ax.set(xlabel="Day of year (0 = January 1)", ylabel="Demand rate (units/day)",
           xlim=(day[0], day[-1]), ylim=(0, None))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_dir / "fig_stockout_likelihood.pdf")
    fig.savefig(out_dir / "fig_stockout_likelihood.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "stockout_ablation")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with (ROOT / "results" / "S1.json").open() as f:
        selection = json.load(f)
    cfg = Cfg(**selection["cfg"])
    grid = Grids(cfg)
    tables = Tables(cfg, grid, cache_dir=ROOT / "tables")
    params = selection["selected"]["capped"]
    base, regime, demand = make_sequences(cfg, N_SKU, RUNS_PER_SKU, seed=TEST_SEED)
    check_likelihood(cfg, grid, tables)
    true_q, true_mu = cfg.adj(base[:, 0, None], base[:, 1, None], regime)
    truth = true_q * true_mu

    metrics, forecasts, trajectories = {}, {}, {}
    scored = slice(cfg.warmup, cfg.T)
    for name, exact in (("censored", False), ("exact_sale", True)):
        env = RecordingEnv(cfg, grid, tables, len(demand), np.random.default_rng(7),
                           exact_stockout_sales=exact)
        per, traj = run_episodes(env, BayesCapped(*params), base, regime, demand, keep_traj=True)
        forecasts[name] = env.forecast
        trajectories[name] = traj
        metrics[name] = {key: per[key] for key in ("cost", "hold", "lost", "fill", "inv")}
        np.testing.assert_allclose(per["cost"], per["hold"] + per["lost"])
        metrics[name]["forecast_bias"] = (env.forecast[:, scored] - truth[:, scored]).mean(axis=1)
        metrics[name]["forecast_mae"] = np.abs(env.forecast[:, scored] - truth[:, scored]).mean(axis=1)
        metrics[name]["zero_inventory_days"] = traj["so"][:, scored].mean(axis=1)
        metrics[name]["sellout_with_inventory_days"] = (1 - traj["so"][:, scored] - traj["full"][:, scored]).mean(axis=1)
        print(f"{name}: mean daily cost {per['cost'].mean():.6f}", flush=True)

    check_paired_paths(trajectories["censored"], trajectories["exact_sale"], demand)
    ref = metrics["censored"]["cost"]
    with np.load(ROOT / "results" / "S1.npz") as saved:
        for key in ("cost", "hold", "lost", "fill", "inv"):
            np.testing.assert_allclose(metrics["censored"][key], saved[f"Bayes-capped__{key}"],
                                       rtol=0, atol=1e-12, err_msg=f"Saved baseline mismatch: {key}")
        draws = sku_bootstrap(N_SKU)
        table1_clustered = {
            row["name"]: paired_cost_gap(ref, saved[f"{row['name']}__cost"], draws, RUNS_PER_SKU)
            for row in selection["rows"] if row["name"] != "Bayes-capped"
        }
    summary = {
        "config_key": cfg.key(),
        "bayes_capped": dict(zip(("kappa", "lookahead", "shift", "cap_multiplier"), params)),
        "initial_on_hand": env.S0,
        "n_sku": N_SKU,
        "runs_per_sku": RUNS_PER_SKU,
        "test_seed": TEST_SEED,
        "demand_sha256": hashlib.sha256(demand.astype("<i8", copy=False).tobytes()).hexdigest(),
        "scored_days": [cfg.warmup, cfg.T - 1],
        "bootstrap": {"unit": "SKU", "draws": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "metrics": {name: {k: float(v.mean()) for k, v in values.items()} for name, values in metrics.items()},
        "extra_cost_exact_sale": paired_cost_gap(ref, metrics["exact_sale"]["cost"], draws, RUNS_PER_SKU),
        "table1_simulation_clustered_recheck": table1_clustered,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with (out_dir / "per_item_year.csv").open("w", newline="") as f:
        fields = list(metrics["censored"])
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sku_index", "replicate_index", "likelihood", *fields])
        for name, values in metrics.items():
            for index in range(len(demand)):
                writer.writerow([*divmod(index, RUNS_PER_SKU), name, *(values[k][index] for k in fields)])
    plot_forecasts(out_dir, cfg, truth, forecasts)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
