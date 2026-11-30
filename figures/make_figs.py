"""Figures of the main simulated setting (200 test item-years): the problem, the beliefs and what PPO learned, plus
the numbers quoted with them.
Run from anywhere:  python figures/make_figs.py
Needs the trained PPO seeds in models/ (S1_cap_s1..6). The rollouts are cached in results/fig_rollouts.npz.
Writes figures/fig_problem.pdf, fig_belief.pdf, fig_rl.pdf (+ .png) and results/figure_stats.json.
(The real-data figure is made by figures/make_fig_real.py.)"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from env import *
from ppo_np import load_agent, softmax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = os.path.join(ROOT, "figures")
# reference palette (light mode), fixed slot order; text inks; neutral surfaces
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, BAND, BAND2 = "#191919", "#666666", "#e6e6e6", "#efefef", "#dbe9fb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "legend.frameon": False})
SEAS = [(60, 120), (240, 300)]

c = Cfg(seasons="60-120,240-300", p_ns=1 / 300, p_sn=0.04, p_ns_in=0.125)
g = Grids(c); tab = Tables(c, g)
base, Z, D = make_sequences(c, 50, 4, seed=202); n = len(base); T = c.T
days = np.arange(T)


def shade_seasons(ax, label=True, color=BAND, bottom=False, ypos=None):
    for k, (a, b) in enumerate(SEAS):
        ax.axvspan(a, b, color=color, lw=0, zorder=0)
        if label:
            y = ypos if ypos is not None else (0.03 if bottom else 0.97)
            ax.text((a + b) / 2, y, f"season {k + 1}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom" if bottom else "top", fontsize=6.3, color=INK2)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlim(0, T - 1); ax.set_xticks([0, 60, 120, 180, 240, 300, 364])


def smooth(x, w):
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


class Ens(Policy):
    def __init__(self, agents): self.agents = agents
    def act(self, env):
        o = env.obs(); return sum(softmax(a.pi.forward(o)) for a in self.agents).argmax(1)


# ---------------------------------------------------------------- rollouts (cached)
cap_pol = lambda: BayesCapped(0.75, 10, 0, 1.0)      # Bayes-capped with the parameters tuned on validation
CACHE = os.path.join(ROOT, "results", "fig_rollouts.npz")


def rollouts():
    """Bayes-capped and the 6-seed PPO ensemble on the test sequences (trajectories), and the demand-rate estimates
    of Croston/SBA, Bayes-stationary and Bayes-HMM under each method's own decisions (the censoring feedback loop)."""
    env = Env2(c, g, tab, n, np.random.default_rng(7))
    per_cap, rec_cap = run_episodes(env, cap_pol(), base, Z, D, keep_traj=True)
    kw = dict(residual=8, base_kind="capped", kappa=0.75, ell=10, delta=0, cmult=1.0)
    env_rl = Env2(c, g, tab, n, np.random.default_rng(7), **kw)
    ags = [load_agent(f"models/S1_cap_s{s}.npz", env_rl.obs_dim, env_rl.n_actions) for s in range(1, 7)]
    per_rl, rec_rl = run_episodes(env_rl, Ens(ags), base, Z, D, keep_traj=True)
    print("check costs: capped", per_cap["cost"].mean().round(3), "RL ens", per_rl["cost"].mean().round(3))

    # demand-rate estimates under each method's own decisions (the censoring feedback loop)
    true_rate = np.stack([np.prod(c.adj(base[:, 0], base[:, 1], Z[:, t]), 0) for t in range(T)], 1)

    def track(pol, est, kw=None):
        e = Env2(c, g, tab, n, np.random.default_rng(7), **(kw or {}))
        e.reset(base=base, Z=Z, D=D); out = np.zeros((n, T))
        for t in range(T):
            out[:, t] = est(e, pol)
            S = pol.act(e); cost, info = e.step(S); pol.observe(e, info)
        return out

    cro = Croston(tab, n, 0.05)
    est_cro = track(cro, lambda e, p: np.clip((1 - p.alpha / 2) / p.pint, 0.01, 1.0) * np.maximum(p.z, 1.0))
    sta = StaticBayes(tab, n, 0.0)
    est_sta = track(sta, lambda e, p: p.post @ (g.Qw * g.Mw))
    est_hmm = track(cap_pol(), lambda e, p: (e.post * g.mean_b[None]).sum((1, 2)))
    for name, est in (("Croston", est_cro), ("Bayes-stationary", est_sta), ("Bayes-HMM", est_hmm)):
        r = est[:, 30:].sum(0) / true_rate[:, 30:].sum(0)
        print(f"{name:17s} est/true (aggregate): days 30-59 {r[:30].mean():.2f}, season1 {r[30:90].mean():.2f}, last 60 days {r[-60:].mean():.2f}")

    return rec_cap, rec_rl, est_cro, est_sta, est_hmm, true_rate


if os.path.exists(CACHE):
    zc = np.load(CACHE, allow_pickle=True)
    rec_cap = zc["rec_cap"].item(); rec_rl = zc["rec_rl"].item()
    est_cro, est_sta, est_hmm = zc["est_cro"], zc["est_sta"], zc["est_hmm"]
    true_rate = zc["true_rate"]
else:
    rec_cap, rec_rl, est_cro, est_sta, est_hmm, true_rate = rollouts()
    np.savez(CACHE, rec_cap=rec_cap, rec_rl=rec_rl, est_cro=est_cro, est_sta=est_sta, est_hmm=est_hmm, true_rate=true_rate)

# ---------------------------------------------------------------- pick an illustrative SKU-year
cand = []
for i in range(n):
    s1 = Z[i, 60:125].sum(); s2 = Z[i, 240:305].sum()
    lost_s = (rec_cap["lost"][i] * Z[i]).sum()
    if s1 > 25 and s2 > 25 and base[i, 0] > 0.17 and base[i, 1] > 3.5 and Z[i, :55].sum() == 0 and Z[i, 130:235].sum() == 0:
        cand.append((lost_s, i))
cand.sort()
i0 = cand[len(cand) // 2][1]
print("example SKU", i0, "q, mu =", base[i0].round(3), "surge days", Z[i0].sum(), "candidates", len(cand))

# ---------------------------------------------------------------- Figure 1: the problem (fig_problem)
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.72), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
shade_seasons(ax)
ax.plot(days, c.pi_day(days), color=BLUE, lw=1.5, label="model")
ax.plot(days, Z.mean(0), color=ORANGE, lw=0.9, label="test items")
style(ax); ax.set_ylim(0, 1); ax.set_xlabel("day of year"); ax.set_ylabel("P(surge on day t)")
ax.legend(loc="center", bbox_to_anchor=(0.535, 0.56), handlelength=1.4)
ax.set_title("(a) Seasonal, hidden demand surges", loc="left")
ax = axs[1]
zz = Z[i0]
for t in range(T):
    if zz[t]:
        ax.axvspan(t - 0.5, t + 0.5, color=BAND2, lw=0, zorder=0)
d_ = rec_cap["demand"][i0]; s_ = rec_cap["sales"][i0]
ax.vlines(days, 0, d_, color="#b3b3b3", lw=0.9, zorder=2)
ax.vlines(days, 0, s_, color=BLUE, lw=0.9, zorder=3)
lost_days = np.where(d_ > s_)[0]
ax.plot(lost_days, d_[lost_days] + 0.8, "v", ms=2.6, color=ORANGE, mec="none", zorder=4)
style(ax); ax.set_xlabel("day of year"); ax.set_ylabel("units")
ax.set_ylim(0, max(d_.max() * 1.18, 5))
ax.legend(handles=[Patch(color=BAND2, label="hidden surge"), Line2D([], [], color="#b3b3b3", lw=1.2, label="true demand"),
                   Line2D([], [], color=BLUE, lw=1.2, label="sales (observed)"),
                   Line2D([], [], marker="v", ls="none", ms=3.5, color=ORANGE, label="censored (stockout)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.3, borderaxespad=0.1)
ax.set_title("(b) One item-year: demand vs. sales", loc="left")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(f"{OUT}/fig_problem.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{OUT}/fig_problem.png", dpi=200, bbox_inches="tight", pad_inches=0.02)

# ---------------------------------------------------------------- Figure 3: beliefs and the censoring trap (fig_belief)
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.68))
ax = axs[0]
for t in range(T):
    if zz[t]:
        ax.axvspan(t - 0.5, t + 0.5, color=BAND2, lw=0, zorder=0)
ax.plot(days, rec_cap["ps"][i0], color=BLUE, lw=1.2)
style(ax); ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_xlabel("day of year"); ax.set_ylabel("P(surge | sales)")
ax.set_title("(a) Surge belief for the item in Fig. 1b", loc="left")
ax = axs[1]
shade_seasons(ax, label=False)
w = 7
ax.plot(days, smooth(true_rate.mean(0), w), color=INK, lw=1.3, label="truth")
ax.plot(days, smooth(est_hmm.mean(0), w), color=BLUE, lw=1.2, label="Bayes-HMM")
ax.plot(days, smooth(est_sta.mean(0), w), color=AQUA, lw=1.2, label="Bayes-stationary")
ax.plot(days, smooth(est_cro.mean(0), w), color=ORANGE, lw=1.2, label="Croston/SBA")
style(ax); ax.set_ylim(0, 3.75); ax.set_yticks([0, 1, 2, 3]); ax.set_xlabel("day of year"); ax.set_ylabel("demand rate (units/day)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.3, labelspacing=0.25, columnspacing=1.0)
ax.set_title("(b) Estimated vs. true demand rate", loc="left")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(f"{OUT}/fig_belief.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{OUT}/fig_belief.png", dpi=200, bbox_inches="tight", pad_inches=0.02)

# ---------------------------------------------------------------- Figure 4: what PPO learned (fig_rl)
off = rec_rl["S"] - rec_rl["base"]
dcost = rec_rl["cost"] - rec_cap["cost"]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.6))
ax = axs[0]; shade_seasons(ax, bottom=True, ypos=0.3)
ax.axhline(0, color=INK2, lw=0.7, ls="--")
ax.plot(days, smooth(off.mean(0), 7), color=ORANGE, lw=1.3)
style(ax); ax.set_xlabel("day of year"); ax.set_ylabel("RL − rule target (units)")
ax.set_title("(a) Correction learned on top of Bayes-capped", loc="left")
ax = axs[1]; shade_seasons(ax)
ax.axhline(0, color=INK2, lw=0.7, ls="--")
ax.plot(days[30:], smooth(dcost.mean(0), 15)[30:], color=ORANGE, lw=1.3)
style(ax); ax.set_xlabel("day of year"); ax.set_ylabel("cost: RL − rule")
ax.set_title("(b) Where the savings come from", loc="left")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(f"{OUT}/fig_rl.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{OUT}/fig_rl.png", dpi=200, bbox_inches="tight", pad_inches=0.02)

# numbers quoted in the text
stats = dict(
    offset_pre_season=float(off[:, [d for d in range(T) if (40 <= d < 60) or (220 <= d < 240)]].mean()),
    offset_in_season=float(off[:, c.in_season(days)].mean()),
    offset_off_season=float(off[:, ~c.in_season(days) & ~((days >= 40) & (days < 60)) & ~((days >= 220) & (days < 240))].mean()),
    dcost_in_season=float(dcost[:, c.in_season(days) & (days >= 30)].mean()),
    dcost_off_season=float(dcost[:, ~c.in_season(days) & (days >= 30)].mean()),
    dcost_surge=float((dcost[:, 30:] * Z[:, 30:]).sum() / Z[:, 30:].sum()),
    dcost_normal=float((dcost[:, 30:] * (1 - Z[:, 30:])).sum() / (1 - Z[:, 30:]).sum()),
    share_in_season_savings=float(dcost[:, 30:][:, c.in_season(days[30:])].sum() / dcost[:, 30:].sum()),
)
print(json.dumps(stats, indent=1))
json.dump(stats, open(os.path.join(ROOT, "results", "figure_stats.json"), "w"), indent=1)
