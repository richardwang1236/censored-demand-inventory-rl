"""Train one PPO policy on the simulator (numpy only).
The reported experiments use the residual variant: the policy outputs an offset in [-R, R] that is added to the target of a
hand-built rule (Bayes-capped), after a behaviour-cloning warm start towards a zero offset. A direct variant (the
policy outputs the target level itself) is also available. Writes <out>.npz (weights; the checkpoint selected on
validation when --ckpt 1), <out>_final.npz (final weights) and <out>.json (arguments, training curve, timing)."""
import argparse, json, time
import numpy as np
from env import Cfg, Grids, Tables, TrainEnv2
from ppo_np import PPOAgent, train_ppo, bc_pretrain

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="{}", help="JSON dict of Cfg overrides, e.g. '{\"p_sn\": 0.0333}'")
ap.add_argument("--residual", type=int, default=0)
ap.add_argument("--base", default="blend", choices=["hmm", "fixed", "blend", "ahead", "prebuild", "capped"], help="heuristic under the residual / BC teacher")
ap.add_argument("--delta", type=int, default=0, help="capped rule: target shift (tuned on validation)")
ap.add_argument("--cmult", type=float, default=1.5, help="capped rule: order cap in multiples of posterior-mean daily demand (tuned on validation)")
ap.add_argument("--kappa", type=float, default=0.5, help="blend weight (use the value tuned on validation)")
ap.add_argument("--ell", type=int, default=0, help="look-ahead days of the heuristic (tuned on validation)")
ap.add_argument("--W", type=int, default=0, help="prebuild window of the heuristic (tuned on validation)")
ap.add_argument("--ss_lo", type=int, default=0, help="(s,S) version of the base rule (fixed order cost): reorder when IP <= S - lo (tuned on validation)")
ap.add_argument("--ss_hi", type=int, default=0, help="(s,S) version of the base rule: order up to S + hi (tuned on validation)")
ap.add_argument("--val_traces", default="", help="npz with val_D: select the checkpoint on these demand traces instead of synthetic validation")
ap.add_argument("--ckpt", type=int, default=1, help="keep the checkpoint with the lowest validation cost (evaluated every 25 iterations)")
ap.add_argument("--comp", type=int, default=0, help="residual policy also observes the fixed and look-ahead components of the base rule")
ap.add_argument("--desync", type=int, default=1, help="start the parallel environments on random calendar days")
ap.add_argument("--priv", type=int, default=2, help="asymmetric critic during training: 0 none, 1 true regime + SKU parameters, 2 also future demand/regime windows (input-driven baseline)")
ap.add_argument("--bc", type=int, default=0, help="vector steps of behaviour cloning before PPO")
ap.add_argument("--bc_smooth", type=float, default=1.5, help="sd (in actions) of the label-smoothing kernel for BC")
ap.add_argument("--belief", type=int, default=1)
ap.add_argument("--steps", type=int, default=4_000_000)
ap.add_argument("--n_envs", type=int, default=64)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--ent", type=float, default=0.01)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()

c = Cfg(**json.loads(args.cfg))
g = Grids(c)
tab = Tables(c, g)
env = TrainEnv2(c, g, tab, args.n_envs, np.random.default_rng(args.seed), residual=args.residual,
                use_belief=bool(args.belief), base_kind=args.base, kappa=args.kappa, ell=args.ell, W=args.W, priv_mode=args.priv, desync=bool(args.desync), comp=args.comp,
                delta=args.delta, cmult=args.cmult, ss_lo=args.ss_lo, ss_hi=args.ss_hi)
env.reset()
agent = PPOAgent(env.obs_dim, env.n_actions, hidden=args.hidden, seed=args.seed, priv_dim=env.priv().shape[1] if args.priv else 0)
t0 = time.time()
if args.bc > 0:
    if args.residual:
        teacher = lambda e: np.full(e.n, e.residual, np.int64)          # zero offset = the heuristic itself
    else:
        teacher = lambda e: np.clip(e.base_target(), 0, e.c.S_max)
    bc_pretrain(env, agent, teacher, n_steps=args.bc, gamma=args.gamma, smooth_sd=args.bc_smooth)
# checkpoint selection on the validation sequences (the same ones used to tune the baselines' hyperparameters)
ckpt = {"best": np.inf, "params": None, "it": -1, "trace": []}
if args.ckpt:
    from env import Env2, NNPolicy, make_sequences, run_episodes
    if args.val_traces:
        Dv = np.load(args.val_traces)["val_D"][:, :c.T]
        val = (np.full((len(Dv), 2), np.nan), np.zeros_like(Dv), Dv)
    else:
        val = make_sequences(c, 50, 2, seed=101)
    venv = Env2(c, g, tab, len(val[0]), np.random.default_rng(7), residual=args.residual, use_belief=bool(args.belief),
                base_kind=args.base, kappa=args.kappa, ell=args.ell, W=args.W, comp=args.comp, delta=args.delta, cmult=args.cmult,
                ss_lo=args.ss_lo, ss_hi=args.ss_hi)
    def callback(it, ag):
        v = float(run_episodes(venv, NNPolicy(ag, "rl"), *val)[0]["cost"].mean())
        ckpt["trace"].append((it, v))
        if v < ckpt["best"]:
            ckpt.update(best=v, it=it, params={k: x.copy() for k, x in ag.pi.params.items()})
        print(f"  [val] iter {it} cost {v:.3f} (best {ckpt['best']:.3f} @ {ckpt['it']})", flush=True)
else:
    callback = None
hist = train_ppo(env, agent, args.steps, seed=args.seed, ent_coef=args.ent, lr=args.lr, clip=args.clip,
                 gamma=args.gamma, log_every=20, callback=callback)
agent.save(args.out + "_final.npz")
if ckpt["params"] is not None:
    agent.pi.params.update(ckpt["params"])
agent.save(args.out + ".npz")
json.dump({"args": vars(args), "cfg": json.loads(args.cfg), "hist": hist, "time": time.time() - t0,
           "ckpt_it": ckpt["it"], "ckpt_val": ckpt["best"], "val_trace": ckpt["trace"],
           "obs_dim": env.obs_dim, "n_actions": env.n_actions}, open(args.out + ".json", "w"))
print("saved", args.out, f"{time.time() - t0:.0f}s", flush=True)
