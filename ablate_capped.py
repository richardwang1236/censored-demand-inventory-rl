"""Ablation of Bayes-capped (Table 2 of the README): add each step of the rule (hedge, look-ahead, cap) to Bayes-HMM
on its own, with the tuned parameters, and evaluate on the test data.

Usage:
  python ablate_capped.py sim     # 200 synthetic test item-years; parameters and config from results/S1.json
  python ablate_capped.py real    # 2011 Online Retail II traces; parameters from results/REAL_rules.json
Writes results/ablation_<setting>.json (mean daily cost, fill rate, mean inventory and the paired 95% CI of the
change relative to Bayes-HMM for every variant)."""
import argparse, json, os, time
import numpy as np
from env import *

ap = argparse.ArgumentParser()
ap.add_argument("setting", choices=["sim", "real"])
args = ap.parse_args()

if args.setting == "sim":
    sel = json.load(open("results/S1.json"))
    c = Cfg(**sel["cfg"])
    test = None
else:
    sel = json.load(open("results/REAL_rules.json"))
    c = Cfg(**json.load(open("real/cfg_real.json")))
kappa, ell, beta, cm = sel["selected"]["capped"]
g = Grids(c); tab = Tables(c, g)
if args.setting == "sim":
    test = make_sequences(c, 50, 4, seed=202)
else:
    D = np.load("real/traces.npz")["test_D"][:, :c.T]
    test = (np.full((len(D), 2), np.nan), np.zeros_like(D), D)

variants = {"Bayes-HMM": lambda: HMMBayes()}
if kappa < 1:
    variants["hedge only"] = lambda: BayesBlend(kappa, 0)
variants["look-ahead only"] = lambda: BayesBlend(1.0, ell)
variants["cap only"] = lambda: BayesCapped(1.0, 0, beta, cm)
if kappa < 1:
    variants["hedge and look-ahead"] = lambda: BayesBlend(kappa, ell)
variants["Bayes-capped (all three)"] = lambda: BayesCapped(kappa, ell, beta, cm)

print(f"[{args.setting}] Bayes-capped parameters kappa={kappa}, ell={ell}, shift={beta}, cap={cm}; {len(test[0])} test sequences")
per = {}
for name, mk in variants.items():
    env = Env2(c, g, tab, len(test[0]), np.random.default_rng(7))
    t0 = time.time(); per[name] = run_episodes(env, mk(), *test)[0]
    s = summarize(per[name])
    print(f"  {name:26s} cost {s['cost'][0]:.3f}  fill {s['fill'][0]:.3f}  inv {s['inv'][0]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
ref = per["Bayes-HMM"]["cost"]
rows = []
for name, p in per.items():
    d = (p["cost"] - ref) / ref.mean() * 100
    rows.append(dict(name=name, cost=float(p["cost"].mean()), change_vs_hmm=float(d.mean()),
                     ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), fill=float(np.nanmean(p["fill"])), inv=float(np.nanmean(p["inv"]))))
    print(f"  {name:26s} vs Bayes-HMM {rows[-1]['change_vs_hmm']:+6.2f}% ± {rows[-1]['ci']:.2f}")
os.makedirs("results", exist_ok=True)
json.dump(dict(setting=args.setting, params=dict(kappa=kappa, ell=ell, shift=beta, cap=cm), rows=rows),
          open(f"results/ablation_{args.setting}.json", "w"), indent=1)
print(f"saved results/ablation_{args.setting}.json")
