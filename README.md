# What You Don't Sell Can't Teach You: RL for Inventory with Censored Demand

Code, trained models, processed data and results for our Stanford AA228/CS238 (Autumn 2026) final project.

A retailer of a slow-moving item observes **sales, not demand**. When the shelf runs empty, a customer who wanted
eight units looks the same as one who wanted two. Forecasts that treat sales as demand therefore underestimate
demand, stock too little and censor even more demand: a *censoring trap*. We study this trap in single-item,
lost-sales inventory control with a replenishment lead time, unknown demand parameters and hidden seasonal demand
surges, posed as a POMDP.

The key observation is that a stockout still carries information: demand was **at least** the stock on the shelf.
We track an exact Bayesian belief that uses this lower bound, build three base-stock rules on it (each adds one
modelling ingredient), and train PPO to learn a **residual correction** on top of the strongest rule.

![The problem](figures/fig_problem.png)

*Figure 1. (a) Probability that an item is in the hidden surge regime on each day of the year. (b) One simulated
item-year: true demand (gray) vs. observed sales (blue); shaded days are hidden surges and triangles mark stockouts,
where demand is censored.*

---

## Contents

- [Main results](#main-results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Reproducing the results](#reproducing-the-results)
- [The problem](#the-problem)
- [Methods](#methods)
- [Real-data pipeline](#real-data-pipeline)
- [Using the code](#using-the-code)
- [Output files](#output-files)
- [Notes and limitations](#notes-and-limitations)
- [Data attribution](#data-attribution)
- [Key references](#key-references)
- [AI use](#ai-use)

---

## Main results

### Stockout likelihood and strict 2011 replay

- **Matched likelihood comparison.** On the same 200 simulated item-years, using the exact-sale likelihood
  when positive inventory sells out raises Bayes-capped's mean daily cost from 10.99 to 12.14
  (+10.45%, paired 95% CI [7.55%, 13.42%]). Fill rate falls from 59.5% to 42.6%.
  [Summary](results/stockout_ablation/summary.json) · [Per-item-year results](results/stockout_ablation/per_item_year.csv)
- **Strict 2011 replay.** The selected Bayesian rule costs 5.011 per day, Croston/SBA costs 5.453
  (+8.82%, paired 95% CI [6.34%, 11.24%]), and the PPO ensemble costs 5.012
  (+0.02%, paired 95% CI [−0.63%, 0.68%]). Validation selected a two-day look-ahead without a
  binding cap in the replay. The calibrated simulator reverses the order of Bayes-HMM and
  Bayes-stationary. [Summary](results/real_strict/summary.json) · [Per-SKU results](results/real_strict/per_sku_2011.csv)

### Original experiments

**Table 1.** Mean daily cost on the test data. *Gap*: paired 95% confidence interval of the cost relative to
Bayes-capped (negative = cheaper). Simulation: 200 test item-years. The original historical replay conditions
on 176 Online Retail II items with November 2011 activity. *Calibrated sim.*: the same comparison on 200
item-years drawn from the simulator calibrated on 2010.

| Policy | Sim. cost | Sim. gap | Real cost | Real gap | Calibrated sim. gap |
|---|---:|---:|---:|---:|---:|
| PPO residual, 6-seed ensemble | **10.88** | **−1.04% ± 0.39** | 5.54 | +0.07% ± 0.10 | −0.04% ± 0.12 |
| PPO residual, 1 seed (picked on validation) | 10.94 | −0.52% ± 0.51 | 5.53 | −0.04% ± 0.24 | +0.00% ± 0.00 |
| Bayes-capped | 10.99 | — | 5.54 | — | — |
| Bayes-HMM | 11.88 | +8.02% ± 1.13 | 7.36 | +32.95% ± 9.33 | +39.21% ± 5.46 |
| Bayes-stationary | 12.77 | +16.20% ± 1.81 | 7.34 | +32.59% ± 8.15 | +24.83% ± 3.58 |
| Croston/SBA | 14.91 | +35.66% ± 4.68 | 6.29 | +13.69% ± 4.90 | +11.64% ± 2.28 |

What the table shows:

- **Croston/SBA falls into the censoring trap.** It is the worst policy in simulation (+36%) with a fill rate of
  17%: every stockout pulls its estimate down, so it stocks less and censors more (Figure 2b below).
- **The censoring-aware belief escapes the trap**, and modelling the hidden regimes helps further. With the same
  correct belief, the decision rule still matters: Bayes-HMM over-stocks (mean inventory 7.0 vs. 4.4 units) and
  costs 8% more than Bayes-capped.
- **PPO learns when to build stock for a season.** The six-seed ensemble is the best policy in simulation. It lowers
  the target by about 1.6 units in the 20 days before each season and raises it by about 0.5 units inside the
  seasons. Single seeds vary (10.94 to 11.14); the ensemble makes the gain reliable.
- **On real data**, Bayes-capped is again the best hand-built rule, Croston/SBA costs 14% more, and the learned
  policy matches Bayes-capped. Real surges last about 7 days (vs. 25 in simulation), barely longer than the 5-day
  lead time, so there is little to anticipate.

**Table 2.** Ablation of Bayes-capped: each of its three steps added to Bayes-HMM on its own, with the tuned
parameters (change relative to Bayes-HMM, paired 95% CI). On the real data validation selects no hedge (κ = 1).

| Rule | Sim. cost | vs. Bayes-HMM | Real cost | vs. Bayes-HMM |
|---|---:|---:|---:|---:|
| Bayes-HMM | 11.88 | — | 7.36 | — |
| hedge only | 11.53 | −2.91% ± 0.50 | n/a | n/a |
| look-ahead only | 11.27 | −5.13% ± 0.82 | 5.67 | −23.02% ± 6.50 |
| cap only | 11.19 | −5.80% ± 0.57 | 5.89 | −19.94% ± 4.97 |
| hedge and look-ahead | 11.24 | −5.33% ± 0.92 | n/a | n/a |
| Bayes-capped (all three) | 10.99 | −7.43% ± 1.05 | 5.54 | −24.78% ± 7.02 |

![Beliefs](figures/fig_belief.png)

*Figure 2. (a) Posterior surge probability for the item of Figure 1b. (b) Estimated vs. true mean demand rate
over the 200 test item-years: Croston/SBA drifts down (the censoring trap); the censoring-aware beliefs do not.*

![What PPO learned](figures/fig_rl.png)

*Figure 3. (a) Mean correction of the PPO ensemble relative to the Bayes-capped target. (b) Daily cost difference
(PPO minus rule): the savings come from the seasons.*

---

## Repository layout

```
.
├── env.py              Simulator, censoring-aware belief, cost tables, the four hand-built rules, episode runner
├── ppo_np.py           PPO (clipped objective, GAE, Adam) and behaviour cloning, written in numpy
├── train.py            Trains one residual-PPO seed
├── evaluate.py         Tunes the rules on validation data, then tests rules, PPO seeds and ensembles (Table 1)
├── ablate_capped.py    Ablation of Bayes-capped (Table 2)
├── ablate_stockout.py  Matched stockout-likelihood ablation within Bayes-capped
├── experiment_stats.py  Paired SKU bootstrap used by both follow-up experiments
├── real_strict_analysis.py  2010 artifact verification and 2011 replay summaries
├── analyze_rl.py       What the PPO ensemble learned (mean correction by season phase / belief / order gap)
├── real_data.py        Online Retail II -> daily demand of 176 seasonal, intermittent items
├── calibrate.py        Fits the simulator's demand model to 2010 by EM; writes real/cfg_real.json, real/traces.npz
├── scripts/
│   ├── run_simulation.sh   Main simulated experiment, end to end
│   ├── run_real.sh         Real-data experiment, end to end
│   ├── run_real_strict.sh  Strict time-split replay, end to end
│   └── make_figures.sh     All figures
├── figures/
│   ├── make_figs.py        Figures 1-3 (+ results/figure_stats.json); the images are written to figures/
│   └── make_fig_real.py    Figure 4 (real data)
├── models/             Trained PPO weights: S1_cap_s1..6 (simulation), REAL_s1..6 (real data), with training logs
├── results/            JSON results behind every reported number (+ per-item-year costs in .npz)
├── real/               Processed Online Retail II data (derived from the UCI dataset, CC BY 4.0)
├── preliminary/        Value-iteration check: tuned base-stock is within 0.18% of the optimum (known demand)
└── requirements.txt
```

`S1` is the name of the main simulated setting and `cap` means "residual on top of Bayes-capped". The simulator
class is called `Env2` for historical reasons.

---

## Installation

Python 3.10 or newer (tested with 3.13). No GPU and no deep-learning framework are needed: PPO is implemented in
numpy.

```bash
git clone https://github.com/richardwang1236/censored-demand-inventory-rl.git
cd censored-demand-inventory-rl
pip install -r requirements.txt        # numpy, scipy, matplotlib; pandas + openpyxl only for real_data.py
```

All scripts are run from the repository root. They set `OMP_NUM_THREADS=1` so that several jobs can run in parallel
without competing for cores.

---

## Reproducing the results

The trained PPO weights, the processed real data and all results are included, so every table and figure can be
regenerated without training. The first run of any script builds the cost tables of its configuration (about a
minute; cached in `tables/`).

| Result | Command | Output | Time (1 core) |
|---|---|---|---|
| Table 1, simulation columns | `scripts/run_simulation.sh` | `results/S1.json` | ~10 min |
| Table 2, simulation | (same script) | `results/ablation_sim.json` | ~1 min |
| Stockout-likelihood ablation | `python ablate_stockout.py` | `results/stockout_ablation/` | ~2 s with cached cost tables |
| PPO behaviour (Figure 3) | (same script) | `results/S1_rl_behaviour.json` | ~1 min |
| Table 1, real-data columns | `scripts/run_real.sh` | `results/REAL_rules.json`, `results/REAL.json`, `results/REALsim.json` | ~10 min |
| Table 2, real data | (same script) | `results/ablation_real.json` | <1 min |
| Figures 1-4 | `scripts/make_figures.sh` | `figures/*.png`, `figures/*.pdf`, `results/figure_stats.json` | ~2 min |
| Base-stock vs. value iteration | `cd preliminary && python run_e1.py --ppo_steps 0` | `preliminary/results/e1.json` | <1 min |

Everything is seeded (common random numbers): rerunning these commands reproduces the numbers and figures
in this README exactly.

The stockout-likelihood ablation reuses the tuned Bayes-capped policy and the 200 simulation test traces.
The two variants use the same likelihood when inventory is zero or sales are below available inventory.
When positive inventory sells out, the comparison variant treats sales as exact demand.
The script checks the three likelihood branches, verifies paired demand and the trajectories through their
first sellout, and checks the original Bayes-capped results against `results/S1.npz`.
It writes paired per-item-year metrics, a demand-forecast figure and relative cost intervals obtained by
bootstrapping the 50 SKUs and retaining all four traces per sampled SKU. It also recomputes intervals for the
saved Table 1 simulation comparisons under the same bootstrap.

### Training from scratch

`run_simulation.sh` and `run_real.sh` train every PPO seed whose weights are missing. To retrain, delete the
weights and pass the number of seeds to train in parallel:

```bash
rm models/S1_cap_s*.npz && scripts/run_simulation.sh 6      # 6 seeds in parallel, ~20 min each on one core
rm models/REAL_s*.npz && scripts/run_real.sh "" 6
```

One seed by hand (the exact settings used for the results):

```bash
python train.py --cfg '{"seasons": "60-120,240-300", "p_ns": 0.0033333333333333335, "p_sn": 0.04, "p_ns_in": 0.125}' \
  --residual 8 --base capped --kappa 0.75 --ell 10 --delta 0 --cmult 1.0 \
  --bc 1000 --bc_smooth 1.5 --lr 3e-4 --clip 0.2 --ent 0.005 --gamma 0.99 \
  --priv 2 --desync 1 --comp 0 --hidden 64 --steps 4000000 --ckpt 0 --seed 1 --out models/S1_cap_s1
```

Training uses fixed seeds, but floating-point differences between numpy/BLAS versions can change individual
seeds slightly; the rule results do not depend on training.

### Rebuilding the real data from the raw file

`real/` already contains the processed data. To rebuild it, download the dataset from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (a zip archive with
`online_retail_II.xlsx`, 43.5 MB), then:

```bash
mv real real_shipped                             # keep the shipped version for comparison
scripts/run_real.sh path/to/online+retail+ii.zip # real_data.py reads the .zip, .xlsx or a .csv export
```

This reruns item selection (`real_data.py`; reading the Excel file takes a few minutes) and calibration
(`calibrate.py`) before the rest of the pipeline.

---

## The problem

**Demand.** Each item-year draws unknown parameters θ = (q, μ) with q ~ U[0.08, 0.30] and μ ~ U[2, 6]. On day t a
customer order arrives with probability q<sub>z</sub>; its size is 1 + NegBin with mean μ<sub>z</sub> (so the
negative binomial part has mean μ<sub>z</sub> − 1) and dispersion 2. Demand is zero on most days and lumpy on the
others. A hidden regime z<sub>t</sub> ∈ {normal,
surge} keeps (q, μ) when normal and raises them to (min(0.9, 3q), 1.5μ) during a surge, about 4.5 times the mean
demand.

**Seasons.** A surge starts with probability 1/8 per day inside two seasons (days 60–119 and 240–299) and 1/300
outside, and ends with probability 1/25 per day (25 days on average). Every policy knows the calendar; none
observes the regime.

**Dynamics and cost.** Each morning the retailer sees its on-hand stock I<sub>t</sub> and the orders still in
transit, and chooses an order-up-to level S<sub>t</sub> ∈ {0, …, 70}. It orders a<sub>t</sub> = max(0,
S<sub>t</sub> − IP<sub>t</sub>), where the inventory position IP<sub>t</sub> counts stock on hand and on the way;
the order arrives L = 5 days later. Sales are s<sub>t</sub> = min(D<sub>t</sub>, I<sub>t</sub>); unmet demand is
lost. The daily cost is h·(I<sub>t</sub> − s<sub>t</sub>) + p·(D<sub>t</sub> − s<sub>t</sub>) with h = 1 and p = 10.

**Observations.** The retailer sees stock, pipeline, past sales and the date, never demand. If s<sub>t</sub> <
I<sub>t</sub>, demand is observed exactly; if s<sub>t</sub> = I<sub>t</sub> > 0, only D<sub>t</sub> ≥
I<sub>t</sub> is known; if I<sub>t</sub> = 0, the day says nothing about demand. The hidden state is
(θ, z<sub>t</sub>). An episode is one item-year of 365 days; the objective is the mean daily cost after a 30-day
warm-up.

| Parameter | Main setting (`S1`) | Calibrated to Online Retail II (`real/cfg_real.json`) |
|---|---|---|
| q, μ prior | U[0.08, 0.30], U[2, 6] | U[0.043, 0.329], U[1.05, 2.47] (5th–95th percentiles of the fitted items) |
| Surge multipliers (q, μ) | 3, 1.5 | 4.77, 3.66 |
| Surge start in / out of season | 1/8, 1/300 per day | 0.083, 0.0082 per day |
| Seasons | days 60–119, 240–299 | 1 Sep – 30 Nov (days 243–333) |
| Mean surge length | 25 days | 7.4 days |
| Lead time, costs | L = 5, h = 1, p = 10 | same |
| Episode | 365 days, 30-day warm-up | 343 days (1 Jan – 9 Dec), 30-day warm-up |

---

## Methods

All five policies are base-stock policies: each morning they compute a target S<sub>t</sub> and order whatever
lifts the inventory position to it. They differ only in how they set the target.

### Censoring-aware belief

The posterior b<sub>t</sub>(z, θ) is kept exactly on a 32 × 32 grid of θ for both regimes (2048 hypotheses). Each
evening it is multiplied by the likelihood of the day's sales and moved one day forward through the
calendar-dependent regime chain T<sub>t+1</sub>:

```math
b_{t+1}(z',\theta) \propto \sum_z b_t(z,\theta)\,\ell(s_t \mid I_t; z,\theta)\,T_{t+1}(z \to z'),\qquad
\ell = \begin{cases}
\Pr(D = s_t \mid z,\theta) & s_t < I_t \\
\Pr(D \ge I_t \mid z,\theta) & s_t = I_t > 0 \\
1 & I_t = 0
\end{cases}
```

A stockout multiplies each hypothesis by its probability of demand *at least* the stock, so hypotheses with large
demand gain weight instead of losing it. Pushing the belief through T<sub>t+1</sub> ⋯ T<sub>t+ℓ</sub> without new
data gives the forecast b<sub>t+ℓ|t</sub> of the regime ℓ days ahead. Code: `Env2.step` and `Env2.regime_forecast`
in `env.py`.

### From a belief to a target: cost tables

For every grid point θ, regime z and level S we simulate 3000 days of base-stock control and record the mean daily
cost C<sub>z</sub>(θ, S) (`Tables` in `env.py`). C̄(θ, S) is the daily cost of using one level S all year while
demand switches between normal and surge (22 simulated years). A rule picks the level with the lowest expected cost
under its belief. Because a lost sale costs as much as ten days of holding, this level leans towards the hypotheses
that need more stock.

### The four hand-built rules (`env.py`)

| Rule | Class | Belief | Target | Tuned on validation |
|---|---|---|---|---|
| **Croston/SBA** | `Croston` | none: exponentially smoothed size of nonzero sales and gap between them, SBA correction (1 − α/2) | best stationary level for the estimates | α ∈ {0.05, 0.1, 0.2, 0.3} |
| **Bayes-stationary** | `StaticBayes` | posterior over θ only (45 × 35 grid), censoring-aware likelihood, optional forgetting | argmin<sub>S</sub> E<sub>θ</sub>[C(θ, S)] | forgetting ∈ {0, 0.002, 0.005, 0.01, 0.02} |
| **Bayes-HMM** | `HMMBayes` | full posterior over (z, θ) | argmin<sub>S</sub> Σ b<sub>t</sub>(z, θ) C<sub>z</sub>(θ, S) | none |
| **Bayes-capped** | `BayesCapped` | full posterior over (z, θ) | hedge, look ahead, cap (below) | κ, ℓ, shift β, cap c |

Bayes-stationary is the classic Bayesian treatment of unobserved lost sales (Lariviere and Porteus, 1999) adapted to
this demand model. Croston/SBA reads sales as demand, so every stockout pulls its estimate down.

**Bayes-capped** fixes three failures of Bayes-HMM, which acts as if today's regime belief will last:

1. **Hedge.** The belief jumps after a single large order. Bayes-capped anchors the target at the best single level
   for the whole year, S<sup>fix</sup> = argmin<sub>S</sub> Σ<sub>θ</sub> b<sub>t</sub>(θ) C̄(θ, S), and moves a
   fraction κ of the way towards the regime-aware level.
2. **Look ahead.** An order placed today arrives L days later, so the regime-aware level is computed from the
   forecast b<sub>t+ℓ|t</sub> instead of today's belief.
3. **Cap.** A base-stock rule refills a whole gap at once; Bayes-capped orders at most ⌈c·m̂<sub>t+ℓ</sub>⌉ units a
   day, where m̂<sub>t+ℓ</sub> is the expected daily demand ℓ days ahead. Capped base-stock is a strong heuristic for
   lost-sales systems (Xin, 2021).

```math
S_t^{\text{cap}} = \min\Big(\operatorname{round}\big(S^{\text{fix}}_t + \kappa\,(S^{\text{HMM}}_{t+\ell\mid t} - S^{\text{fix}}_t)\big) + \beta,\ \ \mathrm{IP}_t + \lceil c\,\hat m_{t+\ell}\rceil\Big)
```

Tuned values: (κ, ℓ, β, c) = (0.75, 10, 0, 1.0) in simulation and (1, 5, 0, 1.5) on the real data. `BayesBlend`
is the same rule without the cap.

### Residual PPO (`train.py`, `ppo_np.py`)

The learned policy does not choose the target from scratch; it corrects Bayes-capped.

- **Inputs and action.** 49 features: on-hand stock and pipeline (6), the last 14 days of sales and stockout flags
  (28), a belief summary (posterior mean and standard deviation of q and μ, P(surge)) (5), calendar features
  (sin/cos of the day, in-season today, in L and in 2L days, distance to the next season start and to the current
  season end) (7), the regime forecast L and 2L days ahead (2), and the rule's target (1). The policy outputs an
  offset δ<sub>t</sub> ∈ {−8, …, 8}; the order goes up to S<sub>t</sub><sup>rule</sup> + δ<sub>t</sub>.
- **Warm start.** Behaviour cloning towards δ = 0 (1000 vector steps of 64 environments, labels smoothed with a
  Gaussian of standard deviation 1.5 actions), so training starts from the rule itself.
- **PPO.** Separate policy and value networks, each an MLP with two tanh layers of 64 units. 64 parallel
  environments, 128 steps per environment per update, 10 epochs, minibatch 1024, Adam with learning rate 3e-4, clip
  0.2, entropy coefficient 0.005, γ = 0.99, GAE λ = 0.95, 4M environment steps per seed (about 20 minutes on one
  CPU core).
- **Input-driven critic.** Demand is exogenous (it does not depend on the actions), so during training the value
  network also sees the true regime, θ and the future demand and regime over seven windows up to 81 days ahead
  (Mao et al., 2019; Pinto et al., 2018). This removes most of the demand noise from the advantage estimates
  without biasing the policy gradient. The policy never sees these inputs. Without them, PPO essentially reproduced
  the rule it was cloned from.
- **Seasons and seeds.** The parallel environments start on random calendar days, so every update mixes all
  phases of the year. We train six seeds; the ensemble averages the six policies' action probabilities and takes
  the most likely offset.
- **Real data.** Same recipe in the calibrated simulator. Every 25 updates the policy is evaluated on the 2010
  traces; `REAL_s<k>.npz` keeps the best checkpoint and `REAL_s<k>_final.npz` the final weights.

### Evaluation protocol (`evaluate.py`)

- **Common random numbers.** All policies face the same demand sequences.
- **Simulation.** Hyperparameters, rule parameters and the "1 seed" PPO policy are chosen on 100 validation
  item-years (50 items × 2 demand seeds, seed 101); every reported number is on 200 separate test item-years
  (50 new items × 4 seeds, seed 202).
- **Real data.** Tuning on the 2010 traces, testing on the 2011 traces (trace-driven: the real daily demand is
  replayed and the policies only see censored sales).
- **Confidence intervals** are paired: 95% CI of the per-item-year cost difference, divided by the mean cost of
  the reference policy.

---

## Real-data pipeline

### 2010 cutoff and held-out 2011 replay

The time-split rerun is available through `bash scripts/run_real_strict.sh all /path/to/online_retail_II.xlsx`.
The `prepare`, `train` and `evaluate` stages can also be run separately. They write under `real/strict/`,
`results/real_strict/` and `logs/real_strict/`, keeping the original replay reproducible.
Run `train` after a new `prepare`. The published summary and per-SKU CSV are included. The inputs,
checkpoints, logs and plots are generated locally.

Raw transactions are split at 1 January 2011 before cleaning or cancellation matching. The activity
filter, cohort, pack sizes and caps use only the pre-cutoff records. Up to 200 eligible SKUs are
sampled with the original seed 0 and kept in the test cohort even if they have no recorded purchases
in 2011. The 2011 cleaned transactions are historical replay outcomes.

EM uses all 365 days of 2010. Rule tuning and PPO checkpoint and seed selection use the first 343
days of 2010. The PPO models are retrained for the original six seeds and 4M-step budget. Configuration,
rules and weights are fingerprinted before the 2011 traces are opened for evaluation. The same 2010
selected PPO seed is used in the replay and the calibrated-simulator comparison.

See `results/real_strict/summary.json` for SKU-paired bootstrap intervals and
`results/real_strict/per_sku_2011.csv` for paired SKU outcomes.
Run `python -m unittest discover -s tests -v` to check the cutoff and paired bootstrap on small fixtures.

### Original retrospective replay

Data: UCI Online Retail II, all transactions of a UK online gift wholesaler from 1 Dec 2009 to 9 Dec 2011.

1. **Cleaning** (`real_data.py`). 1,067,371 order lines → 997,137 after dropping exact duplicates, cancellations
   (invoices starting with "C"), non-positive quantities or prices, stock codes that are not products (postage,
   fees, adjustments) and, for each cancellation, one earlier order line of the same customer, item and quantity.
   Daily demand of an item = total quantity ordered that day, in the item's own pack unit (the median quantity per
   order line in 2010).
2. **Item selection, fixed in advance.** Sold both in Dec 2009–Jan 2010 and in Nov 2011 (active over the whole
   period); intermittent off-season (positive demand on 3–40% of the days of Jan–Aug 2010); seasonal (mean demand in
   Sep–Nov 2010 at least 2.5× the Jan–Aug mean); at least 20 days with demand in 2010. Daily demand above the item's
   2010 99th percentile is treated as a special order and capped, and items whose cap exceeds 40 packs are dropped
   (the cap keeps 95% of the 2010 and 86% of the 2011 volume). 4,699 products → 1,684 active → 231 seasonal and
   intermittent → **176 items**.
3. **Calibration** (`calibrate.py`). The simulator's demand model is fitted to 2010 by EM (Baum–Welch with
   calendar-dependent transitions): per-item (q, μ) and global surge parameters. Writes `real/cfg_real.json` and
   `real/traces.npz` (`val_D` = 2010, `test_D` = 2011).
4. **Rules** are tuned on the 2010 traces; **PPO** is trained in the calibrated simulator with checkpoints chosen on
   the 2010 traces; **everything is tested on 2011**, and, as a check of the simulator, on 200 item-years drawn from
   the calibrated model (`results/REALsim.json`).

![Real data](figures/fig_real.png)

*Figure 4. (a) Weekly transaction volume for the 176 selected items. Calibration and tuning use 2010 traces,
and replay uses 2011 traces. Cohort selection requires sales in November 2011. (b) Probability of the surge
regime by day of year, with the fitted model and EM posterior averaged over items.*

---

## Using the code

Evaluate a rule on the 200 test item-years of the main setting:

```python
import numpy as np
from env import Cfg, Grids, Tables, make_sequences, Env2, BayesCapped, run_episodes, summarize

c = Cfg(seasons="60-120,240-300", p_ns=1/300, p_sn=1/25, p_ns_in=1/8)   # main setting (S1)
g = Grids(c); tab = Tables(c, g)                                         # belief grids and cost tables (cached)
base, Z, D = make_sequences(c, 50, 4, seed=202)                          # test item-years: theta, regimes, demand
env = Env2(c, g, tab, len(base), np.random.default_rng(7))
per, _ = run_episodes(env, BayesCapped(0.75, 10, 0, 1.0), base, Z, D)
print(summarize(per)["cost"])                                            # (10.994, 0.565): mean, 95% half-width
```

A policy is any object with `act(env)`, which returns integer targets for all items at once (a numpy array of
length `env.n`), and `observe(env, info)`, which receives the day's outcome (`info["sales"]`, `info["I_start"]`,
...). The environment exposes the exact belief (`env.post`, shape `(n, 2, 1024)`), `env.IP()`, `env.day()`,
`env.regime_forecast(...)`, `env.belief_stats()` and the targets of the built-in rules (`env.hmm_target(ell)`,
`env.fixed_target()`, `env.blend_target(kappa, ell)`, `env.capped_target(kappa, ell, delta, cmult)`).

Load a trained policy:

```python
from env import NNPolicy
from ppo_np import load_agent
env = Env2(c, g, tab, len(base), np.random.default_rng(7), residual=8, base_kind="capped",
           kappa=0.75, ell=10, delta=0, cmult=1.0)
agent = load_agent("models/S1_cap_s3.npz", env.obs_dim, env.n_actions)
per, _ = run_episodes(env, NNPolicy(agent, "PPO"), base, Z, D)
```

`evaluate.py --help`, `train.py --help` and the docstrings list all options.

---

## Output files

- `results/<tag>.json` (written by `evaluate.py`): `cfg`, `selected` (rule parameters chosen on validation),
  `best_rule`, `seed_spread` (test and validation cost of every PPO seed), and `rows`, one per policy, with `cost`,
  `gap_best` and `ci_best` (paired gap and 95% half-width vs. the best rule, in %), `win_rate`, and `summary`
  (mean and 95% half-width of cost, holding and lost-sales cost, fill rate, mean inventory, stockout days, cost on
  normal and on surge days, ...).
- `results/<tag>.npz`: the same metrics for every item-year, keyed `<policy>__<metric>`.
- `results/ablation_<sim|real>.json`: Table 2.
- `results/S1_rl_behaviour.json`, `results/figure_stats.json`: numbers quoted with Figure 3.
- `models/<name>.json`: training arguments, learning curve, run time and, with `--ckpt 1`, the validation trace.

---

## Notes and limitations

- The study covers a single item at a time and one real dataset. The replayed real demand may itself be censored
  by the wholesaler's own stockouts, and the weekly pattern (the shop is closed on Saturdays) is not modelled.
- In simulation the gain from RL is about 1% and is reliable only with the input-driven critic and the six-seed
  ensemble. On the real data, checkpoint selection on 2010 picks policies that stay at the rule.
- `env.py` also contains options and policies that are off by default and not used in the reported results (shelf life, fixed
  order cost with (s,S) versions of the rules, season-end markdown, supplier capacity, oracle policies, a rollout
  planner). They come from exploratory runs.

---

## Data attribution

`real/` is derived from: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected items, aggregated orders to daily demand
in pack units and fitted a demand model (see [Real-data pipeline](#real-data-pipeline)).

No license has been chosen for the code yet; please contact the authors before reusing it.

---

## Key references

- M. A. Lariviere and E. L. Porteus. Stalking information: Bayesian inventory management with unobserved lost sales.
  *Management Science*, 45(3):346–363, 1999.
- J. D. Croston. Forecasting and stock control for intermittent demands. *Operational Research Quarterly*,
  23(3):289–303, 1972.
- A. A. Syntetos and J. E. Boylan. The accuracy of intermittent demand estimates. *International Journal of
  Forecasting*, 21(2):303–314, 2005.
- L. Xin. Technical note—Understanding the performance of capped base-stock policies in lost-sales inventory models.
  *Operations Research*, 69(1):61–70, 2021.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. Proximal policy optimization algorithms.
  arXiv:1707.06347, 2017.
- H. Mao, S. B. Venkatakrishnan, M. Schwarzkopf and M. Alizadeh. Variance reduction for reinforcement learning in
  input-driven environments. *ICLR*, 2019.

---

## AI use

We used an AI assistant (Claude, Anthropic) in this project. The authors chose the problem, formulated the research questions, and made methodological decisions, including the seasonal setting, the methods to compare, and the real-data evaluation. The AI assistant generated code, ran experiments, collected results, and assisted with LaTeX formatting. The authors reviewed and tested the code.  The authors take full responsibility for the accuracy of the code, the results, and the conclusions.

ChatGPT (OpenAI) assisted with the implementation, execution and verification of the stockout-likelihood
ablation and strict time-split replay, and with report review and LaTeX edits.
