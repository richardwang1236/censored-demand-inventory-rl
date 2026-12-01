"""Main evaluation: the four hand-built rules (Croston/SBA, Bayes-stationary, Bayes-HMM,
Bayes-capped) and residual PPO, with common random numbers. Rule hyperparameters and the RL seed are chosen on the
validation sequences; every reported number is on separate test sequences. With a fixed order cost (K > 0) every
rule is also offered in an (s,S) version whose two extra parameters are tuned on validation.
Sequences can be synthetic (make_sequences: 100 validation and 200 test item-years) or real demand traces
(--traces file.npz with val_D and test_D arrays: validation = 2010, test = 2011)."""
import argparse, json, os, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from env import *
from ppo_np import load_agent, softmax

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="{}")
ap.add_argument("--tag", default="run", help="results are written to results/<tag>.json and .npz")
ap.add_argument("--n_sku", type=int, default=50)
ap.add_argument("--val_seeds", type=int, default=2)
ap.add_argument("--test_seeds", type=int, default=4)
ap.add_argument("--traces", default="", help="npz with val_D, test_D (real demand traces) instead of synthetic sequences")
ap.add_argument("--validation-traces", default="",
                help="use val_D from this archive for validation, including PPO seed selection")
ap.add_argument("--models", nargs="*", default=[], help="path:group  (seeds of one variant share a group name)")
ap.add_argument("--ensembles", nargs="*", default=[], help="name=path1,path2,...  (policy ensemble: average action probabilities)")
ap.add_argument("--fixed_rules", default="", help="JSON of already-selected rule hyperparameters (skip tuning)")
ap.add_argument("--tune-only", action="store_true",
                help="save rule selections without reading or scoring test observations")
args = ap.parse_args()

def replay_episodes(source, key, horizon):
    # True regime and parameters are unknown and unused during replay.
    with np.load(source) as traces:
        D = traces[key][:, :horizon]
    return np.full((len(D), 2), np.nan), np.zeros_like(D), D


c = Cfg(**json.loads(args.cfg)); g = Grids(c); tab = Tables(c, g)
validation_source = args.validation_traces or args.traces
if validation_source:
    val = replay_episodes(validation_source, "val_D", c.T)
else:
    val = make_sequences(c, args.n_sku, args.val_seeds, seed=101)
test = None
if not args.tune_only:
    if args.traces:
        test = replay_episodes(args.traces, "test_D", c.T)
    else:
        test = make_sequences(c, args.n_sku, args.test_seeds, seed=202)
output_dir = (Path("results") / args.tag).parent
log = lambda *a: print(*a, flush=True)


def evaluate(make_pol, seqs, env_kw=None):
    n = len(seqs[0])
    env = Env2(c, g, tab, n, np.random.default_rng(7), **(env_kw or {}))
    return run_episodes(env, make_pol(n), *seqs)[0]


def show(name, per, t0=None):
    s = summarize(per)
    extra = (f" waste {s['waste'][0]:5.2f}" if c.life else "") + (f" md {s['markdown'][0]:5.2f}" if c.md else "") + (f" fix {s['ordering'][0]:5.2f}" if c.K else "")
    log(f"  {name:44s} cost {s['cost'][0]:7.3f} ±{s['cost'][1]:.3f} | hold {s['hold'][0]:5.2f} lost {s['lost'][0]:5.2f}{extra} | "
        f"fill {s['fill'][0]:.3f} inv {s['inv'][0]:5.2f}" + (f" ({time.time()-t0:.0f}s)" if t0 else ""))


# ---------------- tune the rules on validation
test_count = 0 if test is None else len(test[0])
log(f"[{args.tag}] cfg {json.loads(args.cfg)}  key {c.key()}  sequences val {len(val[0])} test {test_count}")
RULES = {
    "croston": lambda hp: (lambda n: Croston(tab, n, hp)),
    "static": lambda hp: (lambda n: StaticBayes(tab, n, hp)),
    "hmm": lambda hp: (lambda n: HMMBayes()),
    "ahead": lambda hp: (lambda n: BayesBlend(*hp)),
    "capped": lambda hp: (lambda n: BayesCapped(*hp)),
}


def with_ss(mkf, ss):
    return mkf if not ss else (lambda n: SSWrap(mkf(n), *ss))


best = json.loads(args.fixed_rules) if args.fixed_rules else {}
if not best:
    log("validation tuning:")

    def tune(fam, hps, ss=None):
        scores = [evaluate(with_ss(RULES[fam](hp), ss), val)["cost"].mean() for hp in hps]
        i = int(np.argmin(scores))
        log(f"  {fam:8s} best {hps[i]} val {scores[i]:.3f}   (" + " ".join(f"{s:.2f}" for s in scores) + ")")
        return hps[i], scores[i]
    best["croston"] = tune("croston", [0.05, 0.1, 0.2, 0.3])[0]
    best["static"] = tune("static", [0.0, 0.002, 0.005, 0.01, 0.02])[0]
    best["hmm"] = None
    k0, l0 = tune("ahead", [(k, l) for k in (0.5, 0.75, 1.0) for l in (2, 5, 10, 15)])[0]
    best["capped"] = tune("capped", [(k0, l0, dl, cm) for dl in (0, 1, 2) for cm in (0.75, 1.0, 1.25, 1.5, 2.5, 99.0)])[0]
    if c.K:
        for fam in ("croston", "static", "hmm", "capped"):
            sss = [(lo, hi) for lo in (1, 2, 3, 4, 6) for hi in (0, 1, 2, 4, 6)]
            scores = [evaluate(with_ss(RULES[fam](best[fam]), s), val)["cost"].mean() for s in sss]
            i = int(np.argmin(scores)); best[fam + "_ss"] = sss[i]
            log(f"  {fam:8s} (s,S) best {sss[i]} val {scores[i]:.3f}")
    log(f"  selected: {best}")

if args.tune_only:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(f"results/{args.tag}.json", "w") as output:
        json.dump(dict(cfg=json.loads(args.cfg), key=c.key(), selected=best, traces=validation_source), output, indent=1)
    log(f"saved validation-only selections to results/{args.tag}.json")
    raise SystemExit

NAMES = {"croston": "Croston/SBA", "static": "Bayes-stationary", "hmm": "Bayes-HMM", "capped": "Bayes-capped"}
log("test:")
results, per_ep, val_cost = {}, {}, {}
for fam in ("croston", "static", "hmm", "capped"):
    ss = tuple(best[fam + "_ss"]) if c.K and best.get(fam + "_ss") else None
    hp = tuple(best[fam]) if isinstance(best[fam], (list, tuple)) else best[fam]
    mkf = with_ss(RULES[fam](hp), ss)
    t0 = time.time(); per = evaluate(mkf, test); per_ep[NAMES[fam]] = per; show(NAMES[fam], per, t0)
    val_cost[NAMES[fam]] = float(evaluate(mkf, val)["cost"].mean())


def env_kw_of(a):
    kw = dict(residual=a["residual"], base_kind=a["base"], use_belief=bool(a["belief"]), kappa=a.get("kappa", 0.5),
              ell=a.get("ell", 0), W=a.get("W", 0), comp=a.get("comp", 0), delta=a.get("delta", 0), cmult=a.get("cmult", 0.0),
              ss_lo=a.get("ss_lo", 0), ss_hi=a.get("ss_hi", 0))
    return kw


groups = defaultdict(list)
for spec in args.models:
    path, grp = spec.split(":")[:2]
    a = json.load(open(path + ".json"))["args"]; env_kw = env_kw_of(a)
    probe = Env2(c, g, tab, 1, np.random.default_rng(0), **env_kw)
    agent = load_agent(path + ".npz", probe.obs_dim, probe.n_actions)
    v = evaluate(lambda n: NNPolicy(agent, grp), val, env_kw)["cost"].mean()
    t0 = time.time(); per = evaluate(lambda n: NNPolicy(agent, grp), test, env_kw)
    groups[grp].append((v, path, per))
    show(f"{grp} [{os.path.basename(path)}] val {v:.3f}", per, t0)
for grp, runs in groups.items():
    runs.sort(key=lambda r: r[0])
    per_ep[grp + " (seed picked on val)"] = runs[0][2]; val_cost[grp + " (seed picked on val)"] = float(runs[0][0])
    costs = [r[2]["cost"].mean() for r in runs]
    results.setdefault("seed_spread", {})[grp] = {"test_cost_per_seed": costs, "val_cost_per_seed": [float(r[0]) for r in runs],
                                                   "paths": [r[1] for r in runs], "mean": float(np.mean(costs)),
                                                   "sd": float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0}


class Ensemble(Policy):
    def __init__(self, agents, name):
        self.agents, self.name = agents, name

    def act(self, env):
        o = env.obs()
        return sum(softmax(ag.pi.forward(o)) for ag in self.agents).argmax(1)


for spec in args.ensembles:
    name, paths = spec.split("=")
    paths = paths.split(",")
    a = json.load(open(paths[0] + ".json"))["args"]; env_kw = env_kw_of(a)
    probe = Env2(c, g, tab, 1, np.random.default_rng(0), **env_kw)
    agents = [load_agent(p + ".npz", probe.obs_dim, probe.n_actions) for p in paths]
    v = evaluate(lambda n: Ensemble(agents, name), val, env_kw)["cost"].mean()
    t0 = time.time(); per = evaluate(lambda n: Ensemble(agents, name), test, env_kw)
    per_ep[name] = per; val_cost[name] = float(v)
    show(f"{name} ({len(paths)} seeds) val {v:.3f}", per, t0)

# ---------------- summary: paired gaps vs the best rule on test
rules = [NAMES[f] for f in ("croston", "static", "hmm", "capped")]
best_rule = min(rules, key=lambda k: per_ep[k]["cost"].mean())
ref = per_ep[best_rule]["cost"]
log(f"\nranking on test ({len(ref)} sequences); paired gap vs the best rule [{best_rule}]:")
rows = []
for k, v in sorted(per_ep.items(), key=lambda kv: kv[1]["cost"].mean()):
    d = v["cost"] - ref
    row = dict(name=k, cost=float(v["cost"].mean()), val_cost=val_cost.get(k), gap_best=float(100 * d.mean() / ref.mean()),
               ci_best=float(100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / ref.mean()), summary=summarize(v),
               win_rate=float((d < 0).mean()))
    rows.append(row)
    log(f"  {k:44s} {row['cost']:7.3f}   vs best rule {row['gap_best']:+6.1f}% ± {row['ci_best']:.1f}   (lower on {100*row['win_rate']:.0f}% of sequences)")
results.update(cfg=json.loads(args.cfg), key=c.key(), selected=best, best_rule=best_rule, rows=rows, traces=args.traces)
if args.validation_traces:
    results["validation_traces"] = args.validation_traces
output_dir.mkdir(parents=True, exist_ok=True)
json.dump(results, open(f"results/{args.tag}.json", "w"), indent=1, default=str)
np.savez(f"results/{args.tag}.npz", **{f"{k}__{m}": x for k, v in per_ep.items() for m, x in v.items()})
log(f"saved results/{args.tag}.json")
