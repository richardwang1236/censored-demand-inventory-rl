"""Preliminary check: with known stationary demand (theta = (0.2, 4)), lead time L = 2 and
lost sales, a tuned base-stock level is within 0.18% of the exact optimum computed by value iteration.
Compares exact value iteration, the tuned base-stock level, the p/(p+h) quantile rule and (optionally) PPO with known
theta on 100 test sequences. Run from this folder:  python run_e1.py --ppo_steps 0   (skip PPO, about a minute)
--hard: stochastic lead time L in {1,2,3} and fixed ordering cost K (not used in the reported results)."""
import argparse, numpy as np, json, os, time, itertools
from core import Config, GridTables, VecEnv, TrainEnv, NNPolicy, run_episodes, summarize
from demand import daily_pmf, sample_demand, quantile_S
from ppo_np import PPOAgent, train_ppo

ap = argparse.ArgumentParser()
ap.add_argument("--hard", type=int, default=0)
ap.add_argument("--K", type=float, default=5.0)
ap.add_argument("--ppo_steps", type=int, default=1_500_000)
args = ap.parse_args()

THETA = (0.2, 4.0)
if args.hard:
    cfg = Config(L=2, L_choices=(1, 2, 3), K=args.K, S_max=15, hist=0, p=10.0)
    Lp = {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}
    tag = "e1_hard"
else:
    cfg = Config(L=2, S_max=15, hist=0, p=10.0)
    Lp = {2: 1.0}
    tag = "e1"
tab = GridTables(cfg)
q, mu = THETA
DM = 60
pmf = daily_pmf(q, mu, cfg.r, DM); pmf[-1] += 1 - pmf.sum()
d_arr = np.arange(DM + 1)
Smax, Lmax = cfg.S_max, cfg.Lmax

# ---- enumerate states (I, P[1..Lmax]) with I + sum(P) <= Smax; at decision time P[Lmax] == 0 unless an order
#      placed with lead time Lmax yesterday... (orders placed today land in slot L; after the shift, slot Lmax is 0,
#      so at decision time P[Lmax] == 0 always). We therefore enumerate P[1..Lmax-1] only when Lmax > 1.
npipe = Lmax - 1
states = [s for s in itertools.product(range(Smax + 1), repeat=1 + npipe) if sum(s) <= Smax]
S_arr = np.array(states); nS = len(states)
index = -np.ones((Smax + 1,) * (1 + npipe), dtype=np.int64)
for k, s in enumerate(states):
    index[s] = k
print(f"{tag}: {nS} states, Lmax={Lmax}, K={cfg.K}")

EC = np.array([(pmf * (cfg.h * np.maximum(I - d_arr, 0) + cfg.p * np.maximum(d_arr - I, 0))).sum() for I in S_arr[:, 0]])
# transitions: for each state k and order a (0..Smax-IP): pipeline Ptilde = P + a at slot L; next I = I - min(d,I) + Ptilde[1]
# next pipeline = Ptilde[2..Lmax]; (slot Lmax after shift is 0)
pairs = []       # (state idx, a)
nxt = []         # list of arrays (n_outcomes,) of next-state indices
wts = []         # matching probabilities
Ls = sorted(Lp.keys()); pL = np.array([Lp[l] for l in Ls])
for k, s in enumerate(states):
    I = s[0]; P = list(s[1:]) + [0] * (Lmax - npipe)   # full pipeline length Lmax, last slot 0
    IP = I + sum(P)
    for a in range(Smax - IP + 1):
        idxs = []; ws = []
        for li, L in enumerate(Ls):
            Pt = P.copy(); Pt[L - 1] += a
            I_next = np.maximum(I - d_arr, 0) + Pt[0]
            rest = tuple(Pt[1:1 + npipe])
            key = (I_next,) + tuple(np.full(DM + 1, r) for r in rest)
            idxs.append(index[key]); ws.append(pL[li] * pmf)
        pairs.append((k, a)); nxt.append(np.concatenate(idxs)); wts.append(np.concatenate(ws))
pairs = np.array(pairs); NXT = np.stack(nxt); WTS = np.stack(wts)
assert (NXT >= 0).all()
gamma = 0.995
V = np.zeros(nS); t0 = time.time()
fixed = cfg.K * (pairs[:, 1] > 0)
for it in range(6000):
    Qsa = EC[pairs[:, 0]] + fixed + gamma * (V[NXT] * WTS).sum(1)
    Vn = np.full(nS, np.inf)
    np.minimum.at(Vn, pairs[:, 0], Qsa)
    if np.abs(Vn - V).max() < 1e-6:
        V = Vn; break
    V = Vn
Qsa = EC[pairs[:, 0]] + fixed + gamma * (V[NXT] * WTS).sum(1)
best_a = np.zeros(nS, dtype=np.int64); bestQ = np.full(nS, np.inf)
for (k, a), qv in zip(pairs, Qsa):
    if qv < bestQ[k]:
        bestQ[k] = qv; best_a[k] = a
print(f"VI converged in {it} sweeps ({time.time()-t0:.0f}s)")


class VIPolicy:
    name = "Value iteration"
    def __init__(self, env): self.env = env
    def observe(self, I, s): pass
    def est(self): return self.env.theta[:, 0], self.env.theta[:, 1]
    def act(self):
        keys = np.concatenate([self.env.I[:, None], self.env.P[:, :npipe]], 1) if npipe > 0 else self.env.I[:, None]
        k = index[tuple(keys.T)]
        return self.env.IP() + best_a[k]


class FixedSS:
    def __init__(self, env, s, S, name): self.env, self.s, self.S, self.name = env, s, S, name
    def observe(self, I, s): pass
    def est(self): return self.env.theta[:, 0], self.env.theta[:, 1]
    def act(self):
        IP = self.env.IP(); return np.where(IP < self.s, self.S, IP)


n = 100
TH = np.tile([THETA], (n, 1))
D_tune = np.stack([sample_demand(np.random.default_rng(50000 + i), q, mu, cfg.r, cfg.T) for i in range(n)])
D_test = np.stack([sample_demand(np.random.default_rng(60000 + i), q, mu, cfg.r, cfg.T) for i in range(n)])

def evalp(pol_fn, D, seed=3):
    env = VecEnv(cfg, n, tab, np.random.default_rng(seed), use_belief=False)
    per, _ = run_episodes(env, pol_fn(env), TH, D)
    return summarize(per), per

# tune (s,S) (or S for base-stock) on tuning sequences
combos = [(s, S) for S in range(Smax + 1) for s in range(0, S + 1)] if args.hard else [(S, S) for S in range(Smax + 1)]
costs = {c: evalp(lambda e, c=c: FixedSS(e, c[0], c[1], "x"), D_tune)[0]["cost"][0] for c in combos}
best = min(costs, key=costs.get)
S_q = quantile_S(q, mu, cfg.r, cfg.L, cfg.frac)
print("tuned", "(s,S)" if args.hard else "S", "=", best, " quantile S =", S_q)

mpath = f"models/{tag}_ppo.npz"
if args.ppo_steps > 0 and not os.path.exists(mpath):
    os.makedirs("models", exist_ok=True)
    env = TrainEnv(cfg, 64, tab, np.random.default_rng(0), use_belief=False, fixed_theta=THETA)
    agent = PPOAgent(env.obs_dim, env.n_actions, seed=0)
    train_ppo(env, agent, args.ppo_steps, log_every=40, seed=0)
    agent.save(mpath)
env0 = VecEnv(cfg, n, tab, np.random.default_rng(3), use_belief=False)
agent = PPOAgent(env0.obs_dim, env0.n_actions)
if args.ppo_steps > 0:
    agent.load(mpath)

label = f"Tuned (s,S)=({best[0]},{best[1]})" if args.hard else f"Tuned base-stock (S*={best[1]})"
results = {}
for name, fn in [("Value iteration", VIPolicy), (label, lambda e: FixedSS(e, best[0], best[1], "bs")),
                 (f"Quantile base-stock (S={S_q})", lambda e: FixedSS(e, S_q, S_q, "bsq")),
                 ("PPO (known theta)", lambda e: NNPolicy(e, agent, "PPO"))][:None if args.ppo_steps > 0 else 3]:
    s, per = evalp(fn, D_test)
    results[name] = {"summary": s, "cost_per_ep": per["cost"].tolist()}
    print(f"{name:34s} cost {s['cost'][0]:.3f} ±{s['cost'][1]:.3f}  fill {s['fill'][0]:.3f}  inv {s['inv'][0]:.2f}  orders/day {s['order_days'][0]:.2f}")
vi = np.array(results["Value iteration"]["cost_per_ep"])
for name in results:
    d = np.array(results[name]["cost_per_ep"]) - vi
    results[name]["gap_vs_VI_pct"] = float(100 * d.mean() / vi.mean())
    results[name]["gap_ci_pct"] = float(100 * 1.96 * d.std(ddof=1) / np.sqrt(n) / vi.mean())
    print(f"  {name:34s} gap vs VI: {results[name]['gap_vs_VI_pct']:+.2f}% ± {results[name]['gap_ci_pct']:.2f}%")
os.makedirs("results", exist_ok=True)
json.dump(results, open(f"results/{tag}.json", "w"), indent=1)
