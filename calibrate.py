"""Real-data pipeline, part 2: fit the demand model of the simulator to the calibration year (2010) by EM
(Baum-Welch with calendar-dependent transitions), then write the calibrated configuration and the trace files.

Model (the same family as the synthetic study): item i has base parameters (q_i, mu_i); a hidden regime z_t in
{normal, surge} multiplies the order probability by surge_q (capped at 0.9) and the mean order size by surge_mu;
surges start with probability p_ns_in on season days (Sep 1 - Nov 30, fixed in advance), p_ns otherwise, and end
with probability p_sn. Daily demand = Bernoulli(q) x (1 + NegBin(mean mu - 1, r)). Per-item (q_i, mu_i) and the
global (surge_q, surge_mu, p_ns_in, p_ns, p_sn) are fitted by EM; r is chosen by likelihood on a small grid.
The calibrated prior box for (q, mu) = 5th-95th percentiles of the fitted per-item values.
Outputs: real/cfg_real.json (Cfg overrides) and real/traces.npz (val_D = 2010, test_D = 2011, both Jan 1 - Dec 9)."""
import argparse, json, os
import numpy as np
from env import Cfg, pmf_batch, DMAX

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="real")
ap.add_argument("--season", default="243-334", help="day-of-year window (Sep 1 - Nov 30 in a non-leap year)")
ap.add_argument("--iters", type=int, default=60)
ap.add_argument("--extra", default="{}", help="cost-structure overrides shared with the synthetic study (JSON)")
ap.add_argument("--horizon", type=int, help="fixed replay horizon when calibrating without a test array")
args = ap.parse_args()

S = np.load(os.path.join(args.dir, "series.npz"), allow_pickle=True)
D = S["D2010"].astype(np.int64)                 # n x 365 (Jan 1 - Dec 31, 2010)
n, T = D.shape
extra = json.loads(args.extra)
has_test = "D2011" in S.files
if args.horizon is None and not has_test:
    ap.error("--horizon is required for a calibration-only archive")
horizon = args.horizon if args.horizon is not None else S["D2011"].shape[1]
if args.horizon is not None and not extra.get("warmup", Cfg.warmup) < extra.get("T", horizon) <= T:
    ap.error("the horizon must include scored days and fit within the calibration trace")
a, b = map(int, args.season.split("-"))
doy = np.arange(T); ins = (doy >= a) & (doy < b)
Dc = np.minimum(D, DMAX)
pos = D > 0
QCAP = 0.9


def emis(q, mu, sq, smu, r):
    """e[i, t, z] = P(D_it | regime z)."""
    e = np.zeros((n, T, 2))
    for z, (qq, mm) in enumerate(((q, mu), (np.minimum(QCAP, sq * q), smu * mu))):
        P = pmf_batch(qq, mm, r)                  # n x (DMAX+1)
        e[:, :, z] = np.take_along_axis(P, Dc, 1)
    return np.maximum(e, 1e-300)


def fb(e, pns_in, pns, psn, pi0):
    """Scaled forward-backward with calendar-dependent transitions; returns gamma (n,T,2), xi01, xi10 (n,T-1), loglik."""
    pns_t = np.where(ins, pns_in, pns)           # probability of a surge start INTO day t
    al = np.zeros((n, T, 2)); cs = np.zeros((n, T))
    al[:, 0] = np.array([1 - pi0, pi0]) * e[:, 0]; cs[:, 0] = al[:, 0].sum(1); al[:, 0] /= cs[:, 0:1]
    for t in range(1, T):
        p = pns_t[t]
        pr0 = al[:, t - 1, 0] * (1 - p) + al[:, t - 1, 1] * psn
        pr1 = al[:, t - 1, 0] * p + al[:, t - 1, 1] * (1 - psn)
        al[:, t, 0] = pr0 * e[:, t, 0]; al[:, t, 1] = pr1 * e[:, t, 1]
        cs[:, t] = al[:, t].sum(1); al[:, t] /= cs[:, t:t + 1]
    be = np.ones((n, T, 2)); xi01 = np.zeros((n, T - 1)); xi10 = np.zeros((n, T - 1)); xi00 = np.zeros((n, T - 1))
    for t in range(T - 2, -1, -1):
        p = pns_t[t + 1]
        nb0 = e[:, t + 1, 0] * be[:, t + 1, 0]; nb1 = e[:, t + 1, 1] * be[:, t + 1, 1]
        be[:, t, 0] = ((1 - p) * nb0 + p * nb1) / cs[:, t + 1]
        be[:, t, 1] = (psn * nb0 + (1 - psn) * nb1) / cs[:, t + 1]
        xi01[:, t] = al[:, t, 0] * p * nb1 / cs[:, t + 1]
        xi10[:, t] = al[:, t, 1] * psn * nb0 / cs[:, t + 1]
        xi00[:, t] = al[:, t, 0] * (1 - p) * nb0 / cs[:, t + 1]
    gam = al * be; gam /= gam.sum(2, keepdims=True)
    return gam, xi00, xi01, xi10, np.log(cs).sum()


def fit(r):
    # initial values: off-season moments; surge multipliers from the season / off-season ratio
    q = np.clip(pos[:, ~ins].mean(1), 0.005, 0.9)
    mu = np.maximum(1.05, (D[:, ~ins] * pos[:, ~ins]).sum(1) / np.maximum(pos[:, ~ins].sum(1), 1))
    sq, smu, pns_in, pns, psn, pi0 = 3.0, 1.3, 0.1, 1 / 300, 1 / 30, 0.02
    ll_old = -np.inf
    for it in range(args.iters):
        e = emis(q, mu, sq, smu, r)
        gam, x00, x01, x10, ll = fb(e, pns_in, pns, psn, pi0)
        # transitions (a start into day t+1 is a season start if day t+1 is a season day)
        in1 = ins[1:]
        pns_in = np.clip(x01[:, in1].sum() / max((x00[:, in1] + x01[:, in1]).sum(), 1e-9), 1e-4, 0.9)
        pns = np.clip(x01[:, ~in1].sum() / max((x00[:, ~in1] + x01[:, ~in1]).sum(), 1e-9), 1e-5, 0.5)
        psn = np.clip(x10.sum() / max(gam[:, :-1, 1].sum(), 1e-9), 1e-3, 0.9)
        pi0 = float(np.clip(gam[:, 0, 1].mean(), 1e-3, 0.5))
        g0, g1 = gam[:, :, 0], gam[:, :, 1]
        # per-item base parameters from normal-regime days, global multipliers from surge days
        q = np.clip((g0 * pos).sum(1) / np.maximum(g0.sum(1), 1e-9), 0.005, 0.9)
        mu = np.where((g0 * pos).sum(1) > 0.5, (g0 * pos * D).sum(1) / np.maximum((g0 * pos).sum(1), 1e-9), mu)
        mu = np.maximum(mu, 1.05)
        sq = float(np.clip((g1 * pos).sum() / max((g1 * q[:, None]).sum(), 1e-9), 1.0, 20.0))
        smu = float(np.clip((g1 * pos * D).sum() / max((g1 * pos * mu[:, None]).sum(), 1e-9), 1.0, 5.0))
        if ll - ll_old < 1e-3 * abs(ll):
            if it > 5:
                break
        ll_old = ll
    return dict(r=r, ll=float(ll), q=q, mu=mu, sq=sq, smu=smu, p_ns_in=float(pns_in), p_ns=float(pns), p_sn=float(psn),
                pi0=pi0, surge_share=float(gam[:, :, 1].mean()), surge_share_season=float(gam[:, ins, 1].mean()), gam=gam)


fits = [fit(r) for r in (1.0, 2.0, 4.0)]
for f in fits:
    print(f"r={f['r']}: loglik {f['ll']:.1f}  surge_q {f['sq']:.2f} surge_mu {f['smu']:.2f}  p_ns_in {f['p_ns_in']:.3f} "
          f"p_ns {f['p_ns']:.4f} p_sn {f['p_sn']:.3f}  surge share {f['surge_share']:.2f} (season {f['surge_share_season']:.2f})")
f = max(fits, key=lambda f: f["ll"])
ql, qh = np.percentile(f["q"], [5, 95]); ml, mh = np.percentile(f["mu"], [5, 95])
cfg = {"seasons": args.season, "p_ns": f["p_ns"], "p_ns_in": f["p_ns_in"], "p_sn": f["p_sn"], "surge_q": f["sq"], "surge_mu": f["smu"],
       "r": f["r"], "q_lo": float(max(ql, 0.01)), "q_hi": float(min(qh, 0.6)), "mu_lo": float(max(ml, 1.05)), "mu_hi": float(max(mh, ml + 0.5)),
       "T": int(horizon)}
cfg.update(extra)
json.dump(cfg, open(os.path.join(args.dir, "cfg_real.json"), "w"), indent=1)
Tt = cfg["T"]
traces = dict(val_D=D[:, :Tt], q_fit=f["q"], mu_fit=f["mu"], gam=f["gam"].astype(np.float32))
if has_test:
    traces["test_D"] = S["D2011"][:, :Tt].astype(np.int64)
np.savez(os.path.join(args.dir, "traces.npz"), **traces)
print("calibrated cfg:", json.dumps(cfg))
print(f"per-item q: median {np.median(f['q']):.3f} [{ql:.3f}, {qh:.3f}]  mu: median {np.median(f['mu']):.2f} [{ml:.2f}, {mh:.2f}]")
