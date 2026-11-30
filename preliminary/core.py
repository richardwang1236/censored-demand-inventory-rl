"""Vectorized lost-sales inventory simulator with censored observations, grid belief, and base-stock / (s,S) policies.

Event order within a day:
  1. morning: on-hand I_t and pipeline P_t observed (yesterday's delivery already added)
  2. choose target level S; order a_t = max(0, S - I_t - sum(P_t)); the order enters pipeline slot L
     (L fixed, or drawn from cfg.L_choices per order -> orders may cross)
  3. demand D_t; sales s_t = min(D_t, I_t); excess lost
  4. cost = h * (I_t - s_t) + p * (D_t - s_t) + K * 1[a_t > 0]; belief updated from (I_t, s_t)
  5. delivery: I_{t+1} = I_t - s_t + P_t[1]; pipeline shifts
"""
import numpy as np
from dataclasses import dataclass
from demand import daily_pmf, sample_demand, quantile_S, convolve_pmf, DMAX


@dataclass
class Config:
    L: int = 4                      # fixed lead time (ignored when L_choices is set)
    L_choices: tuple = None         # e.g. (3, 4, 5, 6): lead time drawn uniformly per order
    K: float = 0.0                  # fixed ordering cost per order placed
    S_max: int = 50
    h: float = 1.0
    p: float = 10.0
    r: float = 2.0
    T: int = 365
    warmup: int = 30
    hist: int = 14
    belief_feat: str = "stats"      # stats | full | both  (features fed to NN policies)
    # prior over theta used for training and evaluation draws (uniform box)
    q_lo: float = 0.1
    q_hi: float = 0.5
    mu_lo: float = 2.0
    mu_hi: float = 8.0
    # belief grid
    nq: int = 50
    nmu: int = 50
    gq_lo: float = 0.02
    gq_hi: float = 0.7
    gmu_lo: float = 1.0
    gmu_hi: float = 10.0
    forget: float = 0.0

    @property
    def Lmax(self):
        return max(self.L_choices) if self.L_choices else self.L

    @property
    def frac(self):
        return self.p / (self.p + self.h)

    @property
    def prior_mean(self):
        return 0.5 * (self.q_lo + self.q_hi), 0.5 * (self.mu_lo + self.mu_hi)

    @property
    def reward_scale(self):
        q, mu = self.prior_mean
        return self.p * q * mu

    def tag(self):
        s = f"p{int(self.p)}"
        if self.L_choices:
            s += "_L" + "".join(map(str, self.L_choices))
        if self.K > 0:
            s += f"_K{int(self.K)}"
        return s


class GridTables:
    """Precomputed likelihood tables on the (q, mu) grid."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.qs = np.linspace(cfg.gq_lo, cfg.gq_hi, cfg.nq)
        self.mus = np.linspace(cfg.gmu_lo, cfg.gmu_hi, cfg.nmu)
        Q, M = np.meshgrid(self.qs, self.mus, indexing="ij")
        self.Q = Q.ravel()
        self.M = M.ravel()
        self.G = len(self.Q)
        self.pmf = np.stack([daily_pmf(q, m, cfg.r) for q, m in zip(self.Q, self.M)])  # G x (DMAX+1)
        self.cdf = np.cumsum(self.pmf, axis=1)
        self.lt_pmf = np.stack([convolve_pmf(self.pmf[g], cfg.L + 1, 250) for g in range(self.G)])
        self.lt_cdf = np.cumsum(self.lt_pmf, axis=1)
        self.prior = np.full(self.G, 1.0 / self.G)
        self.prior_q = float(self.prior @ self.Q)
        self.prior_mu = float(self.prior @ self.M)


def belief_update(post, tab: GridTables, I_start, sales, forget=0.0):
    """In-place Bayes update of post (n x G) from censored sales. Returns post."""
    full = (I_start > 0) & (sales < I_start)
    cens = (I_start > 0) & (sales >= I_start)
    if full.any():
        s = np.minimum(sales[full], DMAX)
        post[full] *= tab.pmf[:, s].T
    if cens.any():
        k = np.minimum(I_start[cens] - 1, DMAX)
        post[cens] *= (1.0 - tab.cdf[:, k]).T
    post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
    if forget > 0:
        post *= (1 - forget)
        post += forget * tab.prior
    return post


def belief_stats(post, tab: GridTables):
    q = post @ tab.Q
    q2 = post @ (tab.Q ** 2)
    m = post @ tab.M
    m2 = post @ (tab.M ** 2)
    return q, np.sqrt(np.maximum(q2 - q * q, 0)), m, np.sqrt(np.maximum(m2 - m * m, 0))


def belief_pooled(post, cfg: Config, k=5):
    """Posterior pooled to (nq/k) x (nmu/k) blocks, flattened; scaled so a concentrated posterior ~ 5."""
    n = post.shape[0]
    b = post.reshape(n, cfg.nq // k, k, cfg.nmu // k, k).sum((2, 4))
    return (b.reshape(n, -1) * 5.0).astype(np.float32)


class VecBelief:
    def __init__(self, tab: GridTables, n: int, forget: float = 0.0):
        self.tab, self.n, self.forget = tab, n, forget
        self.post = np.tile(tab.prior, (n, 1))

    def reset(self, idx=None):
        if idx is None:
            self.post[:] = self.tab.prior
        else:
            self.post[idx] = self.tab.prior

    def update(self, I_start, sales):
        belief_update(self.post, self.tab, I_start, sales, self.forget)

    def stats(self):
        return belief_stats(self.post, self.tab)


class VecEnv:
    """n parallel single-SKU environments. Demand pre-generated (common random numbers) or sampled on the fly."""

    def __init__(self, cfg: Config, n: int, tab: GridTables, rng: np.random.Generator,
                 use_belief=True, switch_prob=0.0, fixed_theta=None):
        self.cfg, self.n, self.tab, self.rng = cfg, n, tab, rng
        self.use_belief = use_belief
        self.switch_prob = switch_prob
        self.fixed_theta = fixed_theta
        self.belief = VecBelief(tab, n, cfg.forget) if use_belief else None
        nb = 0
        if use_belief:
            nb = {"stats": 4, "full": (cfg.nq // 5) * (cfg.nmu // 5), "both": 4 + (cfg.nq // 5) * (cfg.nmu // 5)}[cfg.belief_feat]
        self.obs_dim = 1 + cfg.Lmax + 2 * cfg.hist + nb
        self.residual_K = None
        self.cost_table = None
        self.n_actions = cfg.S_max + 1
        self.last_S = np.zeros(n, dtype=np.int64)
        self.last_base = np.full(n, np.nan)

    def set_residual(self, K, cost_table):
        """Actions become offsets in [-K, K] added to the Bayes-mean rule's target level."""
        self.residual_K, self.cost_table = K, cost_table
        self.n_actions = 2 * K + 1
        self.obs_dim += 1

    # ---- episode management -------------------------------------------------
    def sample_theta(self, k):
        c = self.cfg
        if self.fixed_theta is not None:
            return np.tile(np.array(self.fixed_theta, float), (k, 1))
        return np.stack([self.rng.uniform(c.q_lo, c.q_hi, k), self.rng.uniform(c.mu_lo, c.mu_hi, k)], 1)

    def _init_S(self):
        c = self.cfg
        if self.cost_table is not None:
            return int(self.cost_table.target(np.array([self.tab.prior_q]), np.array([self.tab.prior_mu]), np.array([0]))[0])
        return quantile_S(round(self.tab.prior_q, 3), round(self.tab.prior_mu, 3), c.r, c.L, c.frac)

    def reset(self, thetas=None, demand=None):
        c = self.cfg
        self.theta = self.sample_theta(self.n) if thetas is None else np.array(thetas, float)
        self.demand = demand
        self.t = 0
        self.I = np.full(self.n, self._init_S(), dtype=np.int64)
        self.P = np.zeros((self.n, c.Lmax), dtype=np.int64)
        self.sales_hist = np.zeros((self.n, c.hist), dtype=np.int64)
        self.so_hist = np.zeros((self.n, c.hist), dtype=np.int64)
        if self.belief is not None:
            self.belief.reset()
        self.switch_day = np.full(self.n, -1)
        if self.switch_prob > 0:
            sw = self.rng.random(self.n) < self.switch_prob
            self.switch_day[sw] = self.rng.integers(60, c.T - 60, sw.sum())
            self.theta_new = self.sample_theta(self.n)
        return self.obs()

    def _reset_env(self, idx):
        c = self.cfg
        k = len(idx)
        self.theta[idx] = self.sample_theta(k)
        self.I[idx] = self._init_S()
        self.P[idx] = 0
        self.sales_hist[idx] = 0
        self.so_hist[idx] = 0
        self.t_env[idx] = 0
        if self.belief is not None:
            self.belief.reset(idx)
        if self.switch_prob > 0:
            sw = self.rng.random(k) < self.switch_prob
            self.switch_day[idx] = np.where(sw, self.rng.integers(60, c.T - 60, k), -1)
            self.theta_new[idx] = self.sample_theta(k)

    # ---- observation ----------------------------------------------------------
    def obs(self):
        c = self.cfg
        parts = [self.I[:, None] / c.S_max, self.P / c.S_max]
        if c.hist > 0:
            parts += [self.sales_hist / self.tab.prior_mu, self.so_hist.astype(float)]
        if self.belief is not None:
            if c.belief_feat in ("stats", "both"):
                q, qs, m, ms = self.belief.stats()
                parts.append(np.stack([q, qs, m / 10.0, ms / 10.0], 1))
            if c.belief_feat in ("full", "both"):
                parts.append(belief_pooled(self.belief.post, c))
        if self.residual_K is not None:
            parts.append(self.base_target()[:, None] / c.S_max)
        return np.concatenate(parts, 1).astype(np.float32)

    def IP(self):
        return self.I + self.P.sum(1)

    def base_target(self):
        q, _, m, _ = self.belief.stats()
        return self.cost_table.target(q, m, self.IP())

    # ---- one day ----------------------------------------------------------------
    def step(self, S):
        c = self.cfg
        S = np.asarray(S, dtype=np.int64)
        if self.residual_K is not None:
            self.last_base = self.base_target()
            S = self.last_base + (S - self.residual_K)
        S = np.clip(S, 0, c.S_max)
        self.last_S = S
        a = np.maximum(0, S - self.IP())
        if c.L_choices:
            Ls = self.rng.choice(c.L_choices, self.n)
            self.P[np.arange(self.n), Ls - 1] += a
        else:
            self.P[:, c.L - 1] += a
        if self.demand is not None:
            d = self.demand[:, self.t]
        else:
            d = sample_demand(self.rng, self.theta[:, 0], self.theta[:, 1], c.r, self.n)
        I_start = self.I.copy()
        s = np.minimum(d, I_start)
        lost = d - s
        I_end = I_start - s
        fixed = c.K * (a > 0)
        cost = c.h * I_end + c.p * lost + fixed
        info = dict(I_start=I_start, sales=s, demand=d, lost=lost, I_end=I_end, order=a,
                    hold=c.h * I_end, lostcost=c.p * lost, fixedcost=fixed, full_obs=(I_start > 0) & (s < I_start))
        if self.belief is not None:
            self.belief.update(I_start, s)
        if c.hist > 0:
            self.sales_hist = np.roll(self.sales_hist, 1, axis=1); self.sales_hist[:, 0] = s
            self.so_hist = np.roll(self.so_hist, 1, axis=1); self.so_hist[:, 0] = (s == I_start)
        self.I = I_end + self.P[:, 0]
        self.P[:, :-1] = self.P[:, 1:]; self.P[:, -1] = 0
        self.t += 1
        return cost, info


class TrainEnv(VecEnv):
    """Per-env time counters and auto-reset for RL training."""

    def reset(self, **kw):
        self.t_env = np.zeros(self.n, dtype=np.int64)
        return super().reset(**kw)

    def step(self, S):
        c = self.cfg
        if self.switch_prob > 0:
            hit = self.switch_day == self.t_env
            if hit.any():
                self.theta[hit] = self.theta_new[hit]
        cost, info = super().step(S)
        self.t_env += 1
        done = self.t_env >= c.T
        reward = -cost / c.reward_scale
        if done.any():
            self._reset_env(np.where(done)[0])
        return self.obs(), reward.astype(np.float32), done, info


# ------------------------------------------------------------------------------
# Estimator x decision-rule policies
# ------------------------------------------------------------------------------
class BaseStock:
    """estimator: oracle | croston | bayes ;  rule: cost (tuned table) | quantile ;  mode (bayes): mean | pred."""

    def __init__(self, env: VecEnv, estimator="oracle", rule="cost", mode="mean", cost_table=None,
                 alpha=0.1, sba=True, name=None):
        self.env, self.estimator, self.rule, self.mode, self.ct = env, estimator, rule, mode, cost_table
        self.alpha, self.sba = alpha, sba
        n = env.n
        if estimator == "croston":
            self.z = np.full(n, env.tab.prior_mu)
            self.pint = np.full(n, 1.0 / env.tab.prior_q)
            self.since = np.ones(n)
        self.name = name or {"oracle": "Oracle", "croston": "Croston/SBA",
                             "bayes": "Bayes-mean" if mode == "mean" else "Bayes-pred"}[estimator]

    def observe(self, I_start, s):
        if self.estimator == "croston":
            pos = s > 0
            self.z[pos] += self.alpha * (s[pos] - self.z[pos])
            self.pint[pos] += self.alpha * (self.since[pos] - self.pint[pos])
            self.since[pos] = 0
            self.since += 1

    def est(self):
        if self.estimator == "oracle":
            return self.env.theta[:, 0], self.env.theta[:, 1]
        if self.estimator == "croston":
            corr = (1 - self.alpha / 2) if self.sba else 1.0
            return np.clip(corr / self.pint, 0.01, 1.0), np.maximum(self.z, 1.0)
        q, _, mu, _ = self.env.belief.stats()
        return q, mu

    def act(self):
        c = self.env.cfg
        IP = self.env.IP()
        if self.estimator == "bayes" and self.mode == "pred":
            if self.rule == "cost":
                return self.ct.target_posterior(self.env.belief.post, IP)
            cdf = self.env.belief.post @ self.env.tab.lt_cdf
            return np.array([int(np.searchsorted(row, c.frac - 1e-12)) for row in cdf])
        q, mu = self.est()
        if self.rule == "cost":
            return self.ct.target(q, mu, IP)
        return np.array([quantile_S(round(a, 2), round(b, 2), c.r, c.L, c.frac) for a, b in zip(q, mu)])


class NNPolicy:
    """Wraps a trained numpy agent for evaluation (deterministic)."""

    def __init__(self, env: VecEnv, agent, name="PPO"):
        self.env, self.agent, self.name = env, agent, name

    def observe(self, I_start, s):
        pass

    def est(self):
        if self.env.belief is not None:
            q, _, mu, _ = self.env.belief.stats()
            return q, mu
        return np.full(self.env.n, np.nan), np.full(self.env.n, np.nan)

    def act(self):
        return self.agent.act_det(self.env.obs())


# ------------------------------------------------------------------------------
# Episode runner with metrics
# ------------------------------------------------------------------------------
def run_episodes(env: VecEnv, policy, thetas, demand, track_est=True, switch=None):
    c = env.cfg
    env.reset(thetas=thetas, demand=demand)
    n, T, W = env.n, c.T, c.warmup
    Z = lambda: np.zeros((n, T))
    cost, hold, lostc, fixc, sales, dem, so, full, Iend, Svals, qhat, muhat, qstd = [Z() for _ in range(13)]
    baseS = np.full((n, T), np.nan); orders = Z()
    for t in range(T):
        if switch is not None and t == switch[0]:
            env.theta = np.array(switch[1], float)
        S = policy.act()
        if track_est:
            q, mu = policy.est(); qhat[:, t] = q; muhat[:, t] = mu
            if env.belief is not None:
                qstd[:, t] = env.belief.stats()[1]
        ct, info = env.step(S)
        policy.observe(info["I_start"], info["sales"])
        cost[:, t] = ct; hold[:, t] = info["hold"]; lostc[:, t] = info["lostcost"]; fixc[:, t] = info["fixedcost"]
        sales[:, t] = info["sales"]; dem[:, t] = info["demand"]; so[:, t] = (info["I_start"] == 0)
        full[:, t] = info["full_obs"]; Iend[:, t] = info["I_end"]; Svals[:, t] = env.last_S; baseS[:, t] = env.last_base
        orders[:, t] = info["order"] > 0
    sl = slice(W, T)
    per_ep = dict(
        cost=cost[:, sl].mean(1), hold=hold[:, sl].mean(1), lost=lostc[:, sl].mean(1), fixed=fixc[:, sl].mean(1),
        fill=sales[:, sl].sum(1) / np.maximum(dem[:, sl].sum(1), 1),
        stockout_days=so[:, sl].mean(1), full_obs=full[:, sl].mean(1), inv=Iend[:, sl].mean(1),
        order_days=orders[:, sl].mean(1),
    )
    traj = dict(cost=cost, qhat=qhat, muhat=muhat, qstd=qstd, S=Svals, so=so, baseS=baseS)
    return per_ep, traj


def summarize(per_ep):
    return {k: (float(np.mean(v)), float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in per_ep.items()}
