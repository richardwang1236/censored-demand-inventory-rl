"""What did the PPO ensemble learn? Mean offset relative to the base rule (Bayes-capped) by calendar phase, by surge
belief and by order gap, on the 200 synthetic test item-years.
Usage: python analyze_rl.py '<cfg JSON>' models/S1_cap_s1,...,models/S1_cap_s6 [results/S1_rl_behaviour.json]"""
import json, sys, numpy as np
from env import *
from ppo_np import load_agent, softmax
cfg = json.loads(sys.argv[1]); paths = sys.argv[2].split(",")
c = Cfg(**cfg); g = Grids(c); tab = Tables(c, g)
base, Z, D = make_sequences(c, 50, 4, seed=202); n = len(base)
a = json.load(open(paths[0] + ".json"))["args"]
kw = dict(residual=a["residual"], base_kind=a["base"], kappa=a["kappa"], ell=a["ell"], comp=a.get("comp", 0),
          delta=a.get("delta", 0), cmult=a.get("cmult", 0.0))
env = Env2(c, g, tab, n, np.random.default_rng(7), **kw)
ags = [load_agent(p + ".npz", env.obs_dim, env.n_actions) for p in paths]
env.reset(base=base, Z=Z, D=D)
rec = {k: [] for k in ("off", "gap", "day", "ps", "z")}
for t in range(c.T):
    o = env.obs(); act = sum(softmax(ag.pi.forward(o)) for ag in ags).argmax(1)
    rec["off"].append(act - env.residual); rec["gap"].append(env.base_target() - env.IP()); rec["day"].append(np.full(n, t))
    rec["ps"].append(env.post[:, 1].sum(1)); rec["z"].append(env.z.copy())
    env.step(act)
r = {k: np.concatenate(v) for k, v in rec.items()}
out = {"offset_share": {int(k): float(v) / len(r["off"]) for k, v in zip(*np.unique(r["off"], return_counts=True))}}
phases = {"off-season, >20 days before a season": None, "pre-season (20 days before)": None, "in season": None, "after season (30 days)": None}
d = r["day"]; ins = c.in_season(d); pre = ~ins & c.in_season(d + 20); post = ~ins & c.in_season(d - 30) & ~pre
out["by_phase"] = {"off-season (other)": float(r["off"][~ins & ~pre & ~post].mean()), "pre-season (<=20 days before)": float(r["off"][pre].mean()),
                   "in season": float(r["off"][ins].mean()), "post-season (<=30 days after)": float(r["off"][post].mean())}
out["by_belief"] = {"P(surge)<0.2": float(r["off"][r["ps"] < 0.2].mean()), "0.2-0.8": float(r["off"][(r["ps"] >= 0.2) & (r["ps"] <= 0.8)].mean()),
                    "P(surge)>0.8": float(r["off"][r["ps"] > 0.8].mean())}
out["by_gap"] = {f"[{lo},{hi})": float(r["off"][(r["gap"] >= lo) & (r["gap"] < hi)].mean()) for lo, hi in ((-99, 0), (0, 3), (3, 6), (6, 99))}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "results/S1_rl_behaviour.json", "w"), indent=1)
