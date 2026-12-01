"""Simulator, belief, cost tables and hand-built policies for single-item inventory control with censored,
intermittent demand and hidden, seasonal regime switching (normal <-> surge).

Used in the reported experiments: Cfg, Grids, Tables, make_sequences, Env2 / TrainEnv2 (vectorized environment with the exact
censoring-aware belief), the rules Croston (Croston/SBA), StaticBayes (Bayes-stationary), HMMBayes (Bayes-HMM),
BayesBlend (hedge + look-ahead) and BayesCapped (Bayes-capped), NNPolicy (PPO), run_episodes and summarize.
Other classes and options (oracles, rollout planner, (s,S) wrapper, shelf life, fixed order cost, markdown,
supplier capacity) were used in exploratory runs that are not part of the reported results; they are off by default.

Each SKU has base parameters theta_b = (q, mu) drawn from a box prior. A hidden two-state regime z_t in
{0: normal, 1: surge} modulates them: in a surge the daily order probability is multiplied by surge_q (capped
at q_cap) and the mean order size by surge_mu. Surges end with probability p_sn per day. Surges start with
probability p_ns per day, or, when `seasons` is set (e.g. "60-120,240-300", maintenance seasons on the calendar),
with probability p_ns_in inside a season and p_ns outside it. The calendar is known to every method; the regime
is not. Only sales = min(demand, on-hand) are observed. Lost sales, lead time L, optional shelf life.

Event order within a day t:
  1. morning: on-hand and pipeline observed; regime z_t is hidden
  2. choose target inventory position S; order a = max(0, S - IP) enters pipeline slot L (arrives in L days)
  3. demand D_t ~ regime z_t; sales = min(D_t, on-hand) (oldest units first when perishable); excess lost
  4. cost = h * carried + p * lost + w * expired
  5. beliefs updated from (on-hand at start of day, sales); regime moves to z_{t+1}; delivery arrives
"""
import hashlib, json, os, time
import numpy as np
from dataclasses import dataclass, asdict
from scipy.stats import nbinom

DMAX = 150
YEAR = 365


# ---------------------------------------------------------------------------------------------- config
@dataclass
class Cfg:
    L: int = 5
    S_max: int = 70
    h: float = 1.0
    p: float = 10.0
    w: float = 0.0          # waste cost per expired unit
    life: int = 0           # shelf life in days (0 = non-perishable)
    cap: int = 0            # supplier capacity: max units ordered per day (0 = unlimited)
    md: float = 0.0         # end-of-season markdown: cost per unit still on hand at the end of each season
    K: float = 0.0          # fixed cost per order placed
    r: float = 2.0          # negative-binomial dispersion of order sizes
    T: int = 365
    warmup: int = 30
    hist: int = 14
    # SKU prior (normal-regime parameters), uniform box
    q_lo: float = 0.08
    q_hi: float = 0.30
    mu_lo: float = 2.0
    mu_hi: float = 6.0
    # regime process
    surge_q: float = 3.0
    surge_mu: float = 1.5
    q_cap: float = 0.9
    p_ns: float = 1 / 45     # normal -> surge per day (outside seasons when seasons are set)
    p_sn: float = 1 / 12     # surge -> normal per day
    seasons: str = ""        # e.g. "60-120,240-300": day-of-year windows with a higher surge-start probability
    p_ns_in: float = 1 / 8   # normal -> surge per day inside a season
    end_surge: int = 0       # 1: every surge ends when its season ends (seasonal item: demand falls back after the season)
    # belief grid over base parameters (matched to the prior box)
    nq: int = 32
    nmu: int = 32
    # wide grid for the stationary (regime-agnostic) model
    nqw: int = 45
    nmw: int = 35
    qw_lo: float = 0.02
    qw_hi: float = 0.90
    mw_lo: float = 1.0
    mw_hi: float = 9.5

    def __post_init__(self):
        doy = np.arange(YEAR)
        self._in = np.zeros(YEAR, bool)
        for w in [s for s in self.seasons.split(",") if s.strip()]:
            a, b = map(int, w.split("-"))
            self._in |= (doy >= a) & (doy < b)
        self._pns = np.where(self._in, self.p_ns_in, self.p_ns) if self.seasons else np.full(YEAR, self.p_ns)
        self._psn = np.full(YEAR, self.p_sn)     # probability that a surge ends INTO day d
        if self.end_surge:
            for w in [s for s in self.seasons.split(",") if s.strip()]:
                a, b = map(int, w.split("-"))
                self._psn[b % YEAR] = 1.0
        # days until the next season starts / until the current season ends (calendar features)
        self._dstart = np.full(YEAR, YEAR); self._dend = np.zeros(YEAR)
        self._send = np.zeros(YEAR, bool)        # last day of a season (markdown is charged on that evening's stock)
        for w in [s for s in self.seasons.split(",") if s.strip()]:
            a, b = map(int, w.split("-"))
            self._dstart = np.minimum(self._dstart, (a - doy) % YEAR)
            self._dend = np.where((doy >= a) & (doy < b), b - doy, self._dend)
            self._send[(b - 1) % YEAR] = True
        # periodic marginal P(surge on day-of-year d)
        pi = 0.0; arr = np.zeros(YEAR)
        for _ in range(30):
            for d in range(YEAR):
                arr[d] = pi
                pi = pi * (1 - self._psn[(d + 1) % YEAR]) + (1 - pi) * self._pns[(d + 1) % YEAR]
        self._pi = arr

    @property
    def seasonal(self):
        return bool(self.seasons)

    def pns(self, day):
        """Probability that a surge starts on day `day` (transition into that day)."""
        return self._pns[np.asarray(day) % YEAR]

    def psn(self, day):
        """Probability that a surge ends on day `day` (transition into that day)."""
        return self._psn[np.asarray(day) % YEAR]

    def in_season(self, day):
        return self._in[np.asarray(day) % YEAR]

    def season_end(self, day):
        return self._send[np.asarray(day) % YEAR]

    def pi_day(self, day):
        return self._pi[np.asarray(day) % YEAR]

    def cal_feats(self, day):
        """Calendar features (known to every method): season indicators today, at +L and +2L, and the distance to the
        next season start / current season end (in units of 60 days, capped at 1), plus the day of year as sin/cos."""
        d = np.asarray(day); ang = 2 * np.pi * (d % YEAR) / YEAR
        return np.stack([np.sin(ang), np.cos(ang), self.in_season(d), self.in_season(d + self.L), self.in_season(d + 2 * self.L),
                         np.minimum(self._dstart[d % YEAR], 60) / 60, np.minimum(self._dend[d % YEAR], 60) / 60], 1).astype(float)

    def adj(self, q, mu, z):
        q = np.asarray(q, float); mu = np.asarray(mu, float); z = np.asarray(z)
        return np.where(z == 1, np.minimum(self.q_cap, self.surge_q * q), q), np.where(z == 1, self.surge_mu * mu, mu)

    @property
    def pi_surge(self):
        return float(self._pi.mean())

    @property
    def reward_scale(self):
        rng = np.random.default_rng(0)
        q = rng.uniform(self.q_lo, self.q_hi, 20000); mu = rng.uniform(self.mu_lo, self.mu_hi, 20000)
        qs, ms = self.adj(q, mu, 1)
        mean_d = (1 - self.pi_surge) * (q * mu).mean() + self.pi_surge * (qs * ms).mean()
        return self.p * mean_d

    def key(self):
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        for k in ("T", "warmup", "hist", "md", "K"):   # the base-stock cost tables do not depend on these
            d.pop(k)
        if not d.get("end_surge"):
            d.pop("end_surge", None)
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def pmf_batch(Q, M, r, dmax=DMAX):
    """P(D = d), d = 0..dmax, for D = Bernoulli(q) * (1 + NegBin(mean mu - 1, r)); rows = parameter points."""
    Q = np.asarray(Q, float); M = np.asarray(M, float)
    pnb = r / (r + np.maximum(M - 1.0, 1e-9))
    pz = nbinom.pmf(np.arange(dmax)[None, :], r, pnb[:, None])
    out = np.zeros((len(Q), dmax + 1))
    out[:, 0] = 1 - Q
    out[:, 1:] = Q[:, None] * pz
    out[:, -1] += np.maximum(0.0, 1 - out.sum(1))
    return out


def sample_demand(rng, q, mu, r):
    q = np.asarray(q, float); mu = np.asarray(mu, float)
    pnb = r / (r + np.maximum(mu - 1.0, 1e-9))
    b = rng.random(q.shape) < q
    return (b * (1 + rng.negative_binomial(r, pnb))).astype(np.int64)


def regime_step(rng, z, pns, psn):
    u = rng.random(np.shape(z))
    return np.where(z == 0, (u < pns).astype(np.int64), (u >= psn).astype(np.int64))


def fifo_sell(A, d):
    """A[..., j] = units with j+1 days of life left (j = 0 expires tonight). Sell up to d oldest-first."""
    cum = np.cumsum(A, -1)
    take = np.clip(d[..., None] - (cum - A), 0, A)
    return A - take, take.sum(-1)


def ss_apply(S, IP, lo, hi):
    """(s,S) version of a base-stock target S: order only when IP <= S - lo, and then up to S + hi (lo=1, hi=0 is
    plain base-stock). Returns the level to order up to (IP itself = no order)."""
    return np.where(IP <= S - lo, S + hi, IP)


def expected_outdating(A, m, horizon):
    """Expected number of on-hand units that expire unsold within `horizon` days (FIFO, demand m per day, deterministic
    approximation): A[:, j] = units with j+1 days of life left."""
    cumA = np.cumsum(A, 1); out = np.zeros(len(A))
    for j in range(min(horizon, A.shape[1])):
        out += np.maximum(0.0, cumA[:, j] - (j + 1) * m - out)
    return out


def predict_regime(post, pns_next, psn):
    """HMM prediction step in place: post (n, 2, G); pns_next (n,) or scalar = surge-start prob for the next day."""
    pns_next = np.asarray(pns_next, float).reshape(-1, 1) if np.ndim(pns_next) else pns_next
    psn = np.asarray(psn, float).reshape(-1, 1) if np.ndim(psn) else psn
    p0 = post[:, 0].copy(); p1 = post[:, 1].copy()
    post[:, 0] = p0 * (1 - pns_next) + p1 * psn
    post[:, 1] = p0 * pns_next + p1 * (1 - psn)
    return post


# ---------------------------------------------------------------------------------------------- grids
class Grids:
    def __init__(self, c: Cfg):
        self.c = c
        self.qb = np.linspace(c.q_lo, c.q_hi, c.nq); self.mb = np.linspace(c.mu_lo, c.mu_hi, c.nmu)
        Q, M = np.meshgrid(self.qb, self.mb, indexing="ij"); self.Qb, self.Mb = Q.ravel(), M.ravel()
        self.G = len(self.Qb)
        self.qw = np.linspace(c.qw_lo, c.qw_hi, c.nqw); self.mw = np.linspace(c.mw_lo, c.mw_hi, c.nmw)
        Q, M = np.meshgrid(self.qw, self.mw, indexing="ij"); self.Qw, self.Mw = Q.ravel(), M.ravel()
        self.Gw = len(self.Qw)
        self.pmf_b = np.stack([pmf_batch(*c.adj(self.Qb, self.Mb, z), c.r) for z in (0, 1)])   # (2, G, DMAX+1)
        self.cdf_b = np.cumsum(self.pmf_b, -1)
        self.mean_b = self.pmf_b @ np.arange(DMAX + 1)                                         # (2, G)
        self.pmf_w = pmf_batch(self.Qw, self.Mw, c.r)
        self.cdf_w = np.cumsum(self.pmf_w, -1)
        pi0 = float(c.pi_day(0))
        self.prior_hmm = np.stack([np.full(self.G, (1 - pi0) / self.G), np.full(self.G, pi0 / self.G)])
        self.prior_w = np.full(self.Gw, 1.0 / self.Gw)


def interp_rows(qs, ms, C3, q, mu):
    """Bilinear interpolation of table rows C3[iq, im, :] at points (q, mu)."""
    q = np.clip(np.asarray(q, float), qs[0], qs[-1]); mu = np.clip(np.asarray(mu, float), ms[0], ms[-1])
    iq = np.clip(np.searchsorted(qs, q) - 1, 0, len(qs) - 2)
    im = np.clip(np.searchsorted(ms, mu) - 1, 0, len(ms) - 2)
    wq = ((q - qs[iq]) / (qs[iq + 1] - qs[iq]))[..., None]
    wm = ((mu - ms[im]) / (ms[im + 1] - ms[im]))[..., None]
    return ((1 - wq) * (1 - wm) * C3[iq, im] + wq * (1 - wm) * C3[iq + 1, im]
            + (1 - wq) * wm * C3[iq, im + 1] + wq * wm * C3[iq + 1, im + 1])


# ---------------------------------------------------------------------------------------------- cost tables
def sim_cost_table(c: Cfg, Qs, Ms, switching, days, warm=150, seed=12345):
    """Long-run average daily cost of base-stock level S (S = 0..S_max) at each parameter point.
    switching=False: stationary demand at (Qs[i], Ms[i]). switching=True: (Qs, Ms) are base parameters and
    demand follows the (seasonal) regime process. Demand is shared across S (common random numbers)."""
    rng = np.random.default_rng(seed)
    G = len(Qs); nS = c.S_max + 1
    S = np.arange(nS)[None, :]
    P = np.zeros((G, nS, c.L), np.int64)
    if c.life:
        A = np.zeros((G, nS, c.life), np.int64); A[:, :, -1] = S
    else:
        I = np.tile(S, (G, 1)).astype(np.int64)
    z = (rng.random(G) < c.pi_day(0)).astype(np.int64) if switching else np.zeros(G, np.int64)
    qn, mn = np.asarray(Qs, float), np.asarray(Ms, float)
    qs_, ms_ = c.adj(qn, mn, 1)
    tot = np.zeros((G, nS))
    for t in range(days + warm):
        onhand = A.sum(-1) if c.life else I
        a = np.maximum(0, S - onhand - P.sum(-1))
        if c.cap:
            a = np.minimum(a, c.cap)
        P[:, :, c.L - 1] += a
        qz = np.where(z == 1, qs_, qn); mz = np.where(z == 1, ms_, mn)
        d = sample_demand(rng, qz, mz, c.r)[:, None] * np.ones((1, nS), np.int64)
        if c.life:
            A, s = fifo_sell(A, d)
            waste = A[:, :, 0].copy(); carried = A[:, :, 1:].sum(-1)
            A[:, :, :-1] = A[:, :, 1:]; A[:, :, -1] = P[:, :, 0]
        else:
            s = np.minimum(d, I); waste = 0; carried = I - s
            I = carried + P[:, :, 0]
        cost = c.h * carried + c.p * (d - s) + c.w * waste
        if t >= warm:
            tot += cost
        P[:, :, :-1] = P[:, :, 1:]; P[:, :, -1] = 0
        if switching:
            z = regime_step(rng, z, c.pns(t + 1), c.psn(t + 1))
    return tot / days


class Tables:
    """C_hmm[z, g, S]: stationary cost at the regime-adjusted base-grid point; C_mm[g, S]: cost of a single level under
    the full regime process; C_w[gw, S]: stationary cost on the wide grid. Cached on disk by config key."""

    def __init__(self, c: Cfg, g: Grids, cache_dir="tables", verbose=True):
        self.c, self.g = c, g
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"tables_{c.key()}.npz")
        if os.path.exists(path):
            z = np.load(path); self.C_hmm, self.C_mm, self.C_w = z["C_hmm"], z["C_mm"], z["C_w"]
        else:
            t0 = time.time()
            self.C_hmm = np.stack([sim_cost_table(c, *c.adj(g.Qb, g.Mb, z), False, 3000, seed=11 + z) for z in (0, 1)])
            self.C_mm = sim_cost_table(c, g.Qb, g.Mb, True, 365 * 22, seed=13)
            self.C_w = sim_cost_table(c, g.Qw, g.Mw, False, 3000, seed=17)
            np.savez(path, C_hmm=self.C_hmm, C_mm=self.C_mm, C_w=self.C_w)
            if verbose:
                print(f"cost tables built in {time.time() - t0:.0f}s -> {path}", flush=True)
        G = g.G
        self.C_hmm_flat = self.C_hmm.reshape(2 * G, -1)
        self.S_reg = self.C_hmm.argmin(-1)                       # (2, G) myopic best level per regime state
        self.S_mm = self.C_mm.argmin(-1)                         # (G,) best single level
        self.C_hmm3 = self.C_hmm.reshape(2, c.nq, c.nmu, -1)
        self.C_mm3 = self.C_mm.reshape(c.nq, c.nmu, -1)
        self.C_w3 = self.C_w.reshape(c.nqw, c.nmw, -1)

    def best_regime(self, q, mu, z):
        out = np.empty(len(q), np.int64)
        for zz in (0, 1):
            m = z == zz
            if m.any():
                out[m] = interp_rows(self.g.qb, self.g.mb, self.C_hmm3[zz], q[m], mu[m]).argmin(-1)
        return out

    def best_mm(self, q, mu):
        return interp_rows(self.g.qb, self.g.mb, self.C_mm3, q, mu).argmin(-1)

    def best_wide(self, q, mu):
        return interp_rows(self.g.qw, self.g.mw, self.C_w3, q, mu).argmin(-1)


# ---------------------------------------------------------------------------------------------- data
def make_sequences(c: Cfg, n_sku, n_seed, seed):
    """Fixed evaluation sequences (common random numbers): base params, regime paths, demands. Day 0 = Jan 1."""
    rng = np.random.default_rng(seed)
    base = np.stack([rng.uniform(c.q_lo, c.q_hi, n_sku), rng.uniform(c.mu_lo, c.mu_hi, n_sku)], 1)
    base = np.repeat(base, n_seed, 0)
    n = len(base)
    Z = np.zeros((n, c.T), np.int64); D = np.zeros((n, c.T), np.int64)
    z = (rng.random(n) < c.pi_day(0)).astype(np.int64)
    for t in range(c.T):
        Z[:, t] = z
        q, mu = c.adj(base[:, 0], base[:, 1], z)
        D[:, t] = sample_demand(rng, q, mu, c.r)
        z = regime_step(rng, z, c.pns(t + 1), c.psn(t + 1))
    return base, Z, D


# ---------------------------------------------------------------------------------------------- environment
class Env2:
    """n parallel SKUs. Holds the correctly specified regime-aware (HMM) belief, which the Bayes rules and the RL
    policies read. Evaluation mode uses pre-generated (base, Z, D); training mode samples on the fly and auto-resets.
    base_kind (heuristic under a residual policy): hmm | fixed | blend | ahead."""

    def __init__(self, c: Cfg, g: Grids, tab: Tables, n, rng, train=False, residual=0, use_belief=True,
                 base_kind="hmm", kappa=0.5, ell=0, W=0, comp=0, delta=0, cmult=0.0, ss_lo=0, ss_hi=0,
                 exact_stockout_sales=False):
        self.c, self.g, self.tab, self.n, self.rng, self.train = c, g, tab, n, rng, train
        self.residual = residual
        self.use_belief = use_belief
        self.exact_stockout_sales = exact_stockout_sales
        self.base_kind, self.kappa, self.ell, self.W = base_kind, kappa, ell, W
        self.comp = comp   # residual policy also observes the two components of the blend (fixed and look-ahead levels)
        self.delta, self.cmult = delta, cmult   # parameters of the capped base rule (base_kind "capped")
        self.ss_lo, self.ss_hi = ss_lo, ss_hi   # (s,S) version of the base rule (fixed order cost): order only if IP <= S - lo, then up to S + hi
        self.S0 = int((g.prior_hmm.reshape(-1) @ tab.C_hmm_flat).argmin())
        nb = 5 if use_belief else 0
        ncal = 9 if c.seasonal else 0
        self.obs_dim = (c.life if c.life else 1) + c.L + 2 * c.hist + nb + ncal + (1 if residual else 0) + (2 if residual and comp else 0)
        self.n_actions = 2 * residual + 1 if residual else c.S_max + 1
        self.cfg = c

    # ---- state helpers
    def onhand(self):
        return self.A.sum(1) if self.c.life else self.I

    def IP(self):
        return self.onhand() + self.P.sum(1)

    def day(self):
        return self.t_env

    def _init_inventory(self, idx):
        if self.c.life:
            self.A[idx] = 0; self.A[idx, -1] = self.S0
        else:
            self.I[idx] = self.S0
        self.P[idx] = 0
        self.sales_hist[idx] = 0; self.so_hist[idx] = 0
        self.post[idx] = self.g.prior_hmm
        self._cache_t = -1

    def reset(self, base=None, Z=None, D=None):
        c, n = self.c, self.n
        self.Z, self.D = Z, D
        if base is None:
            base = np.stack([self.rng.uniform(c.q_lo, c.q_hi, n), self.rng.uniform(c.mu_lo, c.mu_hi, n)], 1)
        self.base = np.array(base, float)
        self.t = 0
        self.t_env = np.zeros(n, np.int64)
        self.z = Z[:, 0].copy() if Z is not None else (self.rng.random(n) < c.pi_day(0)).astype(np.int64)
        if c.life:
            self.A = np.zeros((n, c.life), np.int64)
        else:
            self.I = np.zeros(n, np.int64)
        self.P = np.zeros((n, c.L), np.int64)
        self.sales_hist = np.zeros((n, c.hist), np.int64); self.so_hist = np.zeros((n, c.hist), np.int64)
        self.post = np.zeros((n, 2, self.g.G))
        self._init_inventory(np.arange(n))
        self.last_S = np.zeros(n, np.int64); self.last_base = np.zeros(n, np.int64)
        self._comp_t = -1
        return self.obs()

    # ---- belief and heuristic levels
    def regime_forecast(self, ks):
        """P(surge on day t+k | data so far) for k in ks, from today's regime belief and the calendar-dependent chain."""
        c = self.c; p = self.post[:, 1].sum(1); d = self.day(); out = {}
        for k in range(1, max(ks) + 1):
            p = p * (1 - c.psn(d + k)) + (1 - p) * c.pns(d + k)
            out[k] = p
        return np.stack([out[k] for k in ks], 1)

    def belief_stats(self):
        pb = self.post.sum(1)
        q = pb @ self.g.Qb; q2 = pb @ self.g.Qb ** 2
        m = pb @ self.g.Mb; m2 = pb @ self.g.Mb ** 2
        ps = self.post[:, 1].sum(1)
        return q, np.sqrt(np.maximum(q2 - q * q, 0)), m, np.sqrt(np.maximum(m2 - m * m, 0)), ps

    def hmm_target(self, ell=0):
        """Bayes-HMM rule: posterior-expected stationary cost for each (regime, theta); with ell > 0 the regime
        belief is first propagated ell days ahead through the (calendar-dependent) transition model."""
        post = self.post
        if ell > 0:
            post = post.copy()
            for k in range(1, ell + 1):
                predict_regime(post, self.c.pns(self.day() + k), self.c.psn(self.day() + k))
        return (post.reshape(self.n, -1) @ self.tab.C_hmm_flat).argmin(1)

    def fixed_target(self):
        """Bayes-fixed rule: posterior over theta, best single level under the regime process."""
        return (self.post.sum(1) @ self.tab.C_mm).argmin(1)

    def blend_target(self, kappa, ell=0):
        """Bayes-blend rule: fixed level moved a fraction kappa towards the (look-ahead) regime-aware level."""
        sf = self.fixed_target(); sh = self.hmm_target(ell)
        self._last_comp = (sf, sh)
        return np.rint(sf + kappa * (sh - sf)).astype(np.int64)

    def prebuild_target(self, kappa, ell, W):
        """Bayes-prebuild rule (for a capacitated supplier): the Bayes-blend level plus the expected demand in excess
        of the daily capacity over the W days after today's order arrives (anticipation stock)."""
        base = self.blend_target(kappa, ell)
        c = self.c
        if not c.cap or W <= 0:
            return base
        post = self.post.copy(); day = self.day(); B = np.zeros(self.n)
        for k in range(1, c.L + W + 1):
            predict_regime(post, c.pns(day + k), c.psn(day + k))
            if k > c.L:
                B += np.maximum(0.0, (post * self.g.mean_b[None]).sum((1, 2)) - c.cap)
        return np.clip(base + np.rint(B).astype(np.int64), 0, c.S_max)

    def capped_target(self, kappa, ell, delta, cmult):
        """Capped base-stock version of the look-ahead blend rule: target raised by delta, each order capped at
        cmult x the posterior-mean daily demand expected `ell` days ahead (Bayes-capped)."""
        S = self.blend_target(kappa, ell) + delta
        post = self.post.copy()
        for k in range(1, max(ell, 1) + 1):
            predict_regime(post, self.c.pns(self.day() + k), self.c.psn(self.day() + k))
        m = (post * self.g.mean_b[None]).sum((1, 2))
        cap = np.maximum(1, np.ceil(cmult * m)).astype(np.int64)
        return np.minimum(S, self.IP() + cap)

    def base_target(self):
        """Heuristic level the residual policy adds its offset to (cached per day)."""
        if self._cache_t != self.t:
            k = self.base_kind
            if k == "hmm":
                self._cache = self.hmm_target()
            elif k == "fixed":
                self._cache = self.fixed_target()
            elif k == "prebuild":
                self._cache = self.prebuild_target(self.kappa, self.ell, self.W)
            elif k == "capped":
                self._cache = self.capped_target(self.kappa, self.ell, self.delta, self.cmult)
            else:
                self._cache = self.blend_target(self.kappa, self.ell if k in ("ahead", "blend") else 0)
            if self.ss_lo > 0:
                self._cache = ss_apply(self._cache, self.IP(), self.ss_lo, self.ss_hi)
            self._cache_t = self.t
        return self._cache

    def priv(self):
        """Privileged features for an asymmetric critic, used during training only; the policy never sees them.
        priv_mode 1: true regime and SKU parameters. priv_mode 2: also the future exogenous inputs (demand and regime
        sums over windows ahead) -- an input-driven baseline (Mao et al., ICLR 2019), valid because demand does not
        depend on the actions."""
        c = self.c
        f = [self.z, self.base[:, 0] / c.q_hi, self.base[:, 1] / c.mu_hi]
        if getattr(self, "priv_mode", 1) >= 2 and self.D is not None:
            if not hasattr(self, "_cumD") or self._cum_src is not self.D:
                self._cumD = np.concatenate([np.zeros((self.n, 1)), np.cumsum(self.D, 1)], 1)
                self._cumZ = np.concatenate([np.zeros((self.n, 1)), np.cumsum(self.Z, 1)], 1)
                self._cum_src = self.D
            r = np.arange(self.n); t = self.t_env; L = c.L
            for a, b in ((0, 1), (1, L), (L, L + 1), (L + 1, 2 * L + 1), (2 * L + 1, 4 * L + 1), (4 * L + 1, 8 * L + 1), (8 * L + 1, 16 * L + 1)):
                i0 = np.minimum(t + a, c.T); i1 = np.minimum(t + b, c.T)
                f.append((self._cumD[r, i1] - self._cumD[r, i0]) / (4.0 * (b - a)))
                f.append((self._cumZ[r, i1] - self._cumZ[r, i0]) / (b - a))
        return np.stack(f, 1).astype(np.float32)

    def _belief_update(self, I_start, s):
        g = self.g
        in_stock = I_start > 0
        exact = in_stock if self.exact_stockout_sales else in_stock & (s < I_start)
        censored = in_stock & ~exact
        if exact.any():
            self.post[exact] *= g.pmf_b[:, :, np.minimum(s[exact], DMAX)].transpose(2, 0, 1)
        if censored.any():
            self.post[censored] *= 1.0 - g.cdf_b[:, :, np.minimum(I_start[censored] - 1, DMAX)].transpose(2, 0, 1)
        self.post /= np.maximum(self.post.sum((1, 2), keepdims=True), 1e-300)

    # ---- observation
    def obs(self):
        c = self.c
        oh = self.A / c.S_max if c.life else self.I[:, None] / c.S_max
        parts = [oh, self.P / c.S_max]
        if c.hist:
            parts += [self.sales_hist / 5.0, self.so_hist.astype(float)]
        if self.use_belief:
            q, qs, m, ms, ps = self.belief_stats()
            parts.append(np.stack([q / c.q_hi, qs / c.q_hi, m / c.mu_hi, ms / c.mu_hi, ps], 1))
        if c.seasonal:
            parts += [c.cal_feats(self.day()), self.regime_forecast((c.L, 2 * c.L))]
        if self.residual:
            parts.append(self.base_target()[:, None] / c.S_max)
            if self.comp:
                if self._comp_t != self.t:
                    self._comp = np.stack(self._last_comp, 1) / c.S_max; self._comp_t = self.t
                parts.append(self._comp)
        return np.concatenate(parts, 1).astype(np.float32)

    # ---- one day
    def step(self, S):
        c, n = self.c, self.n
        S = np.asarray(S, np.int64)
        if self.residual:
            self.last_base = self.base_target()
            S = self.last_base + (S - self.residual)
        S = np.clip(S, 0, c.S_max)
        self.last_S = S
        a = np.maximum(0, S - self.IP())
        if c.cap:
            a = np.minimum(a, c.cap)
        self.P[:, c.L - 1] += a
        if self.D is not None:
            d = self.D[np.arange(n), np.minimum(self.t_env, c.T - 1)]
        else:
            q, mu = c.adj(self.base[:, 0], self.base[:, 1], self.z)
            d = sample_demand(self.rng, q, mu, c.r)
        I_start = self.onhand().copy()
        if c.life:
            self.A, s = fifo_sell(self.A, d)
            waste = self.A[:, 0].copy(); carried = self.A[:, 1:].sum(1)
            self.A[:, :-1] = self.A[:, 1:]; self.A[:, -1] = self.P[:, 0]
        else:
            s = np.minimum(d, I_start); waste = np.zeros(n, np.int64); carried = I_start - s
            self.I = carried + self.P[:, 0]
        self.P[:, :-1] = self.P[:, 1:]; self.P[:, -1] = 0
        lost = d - s
        mdc = c.md * carried * c.season_end(self.day()) if c.md else np.zeros(n)
        fixc = c.K * (a > 0) if c.K else np.zeros(n)
        cost = c.h * carried + c.p * lost + c.w * waste + mdc + fixc
        info = dict(I_start=I_start, sales=s, demand=d, lost=lost, carried=carried, waste=waste, order=a,
                    z=self.z.copy(), full_obs=(I_start > 0) & (s < I_start), mdc=mdc, fixc=fixc)
        nxt = self.day() + 1
        if self.use_belief or self.residual:
            self._belief_update(I_start, s)
            predict_regime(self.post, c.pns(nxt), c.psn(nxt))
        if c.hist:
            self.sales_hist = np.roll(self.sales_hist, 1, 1); self.sales_hist[:, 0] = s
            self.so_hist = np.roll(self.so_hist, 1, 1); self.so_hist[:, 0] = s >= I_start
        if self.Z is not None:
            self.z = self.Z[np.arange(n), np.minimum(self.t_env + 1, c.T - 1)].copy()
        else:
            self.z = regime_step(self.rng, self.z, c.pns(nxt), c.psn(nxt))
        self.t += 1; self.t_env += 1
        self._cache_t = -1
        return cost, info


class TrainEnv2(Env2):
    """Training environment: each episode is a fresh SKU-year whose regime path and demands are drawn at reset
    (so that an input-driven critic can see the future exogenous inputs); auto-resets."""

    def __init__(self, *a, priv_mode=1, desync=True, **kw):
        kw["train"] = True
        super().__init__(*a, **kw)
        self.priv_mode = priv_mode
        self.desync = desync

    def _gen(self, m):
        c, rng = self.c, self.rng
        base = np.stack([rng.uniform(c.q_lo, c.q_hi, m), rng.uniform(c.mu_lo, c.mu_hi, m)], 1)
        Z = np.zeros((m, c.T), np.int64); D = np.zeros((m, c.T), np.int64)
        z = (rng.random(m) < c.pi_day(0)).astype(np.int64)
        for t in range(c.T):
            Z[:, t] = z
            q, mu = c.adj(base[:, 0], base[:, 1], z)
            D[:, t] = sample_demand(rng, q, mu, c.r)
            z = regime_step(rng, z, c.pns(t + 1), c.psn(t + 1))
        return base, Z, D

    def reset(self):
        base, Z, D = self._gen(self.n)
        o = super().reset(base=base, Z=Z, D=D)
        if self.desync:
            # spread the parallel environments over the calendar: each one's first episode starts on a random day,
            # so that every PPO batch mixes in-season and off-season days (afterwards episodes run Jan 1 - Dec 31)
            c = self.c
            self.t_env = self.rng.integers(0, c.T, self.n)
            self.z = self.Z[np.arange(self.n), self.t_env].copy()
            pi = c.pi_day(self.t_env)
            self.post[:, 0] = (1 - pi)[:, None] / self.g.G; self.post[:, 1] = pi[:, None] / self.g.G
            self._cache_t = -1
            o = self.obs()
        return o

    def step(self, S):
        cost, info = super().step(S)
        done = self.t_env >= self.c.T
        if done.any():
            idx = np.where(done)[0]
            base, Z, D = self._gen(len(idx))
            self.base[idx] = base; self.Z = self.Z.copy(); self.D = self.D.copy()
            self.Z[idx] = Z; self.D[idx] = D
            self.z[idx] = Z[:, 0]
            self.t_env[idx] = 0
            self._init_inventory(idx)
        return self.obs(), (-cost / self.c.reward_scale).astype(np.float32), done, info


# ---------------------------------------------------------------------------------------------- policies
class Policy:
    name = "policy"

    def act(self, env):
        raise NotImplementedError

    def observe(self, env, info):
        pass


class OracleRegime(Policy):
    """Knows the SKU's parameters and today's regime; uses the best stationary level for that regime."""
    name = "Oracle-regime"

    def __init__(self, tab):
        self.tab = tab

    def act(self, env):
        return self.tab.best_regime(env.base[:, 0], env.base[:, 1], env.z)


class OracleMM(Policy):
    """Knows the SKU's parameters and the regime process (not today's regime); best single level."""
    name = "Oracle-fixed"

    def __init__(self, tab):
        self.tab = tab

    def act(self, env):
        return self.tab.best_mm(env.base[:, 0], env.base[:, 1])


class Croston(Policy):
    """Croston/SBA: exponentially smoothed size of nonzero sales and gap between them (smoothing alpha), SBA bias
    correction (1 - alpha/2); the target is the best stationary base-stock level for the estimated parameters.
    It reads sales as demand, so every stockout pulls the estimates down."""

    def __init__(self, tab, n, alpha=0.1, name=None):
        self.tab, self.alpha = tab, alpha
        c = tab.c
        q0 = 0.5 * (c.q_lo + c.q_hi); m0 = 0.5 * (c.mu_lo + c.mu_hi)
        self.z = np.full(n, m0); self.pint = np.full(n, 1 / q0); self.since = np.ones(n)
        self.name = name or f"Croston/SBA (a={alpha})"

    def observe(self, env, info):
        s = info["sales"]; pos = s > 0
        self.z[pos] += self.alpha * (s[pos] - self.z[pos])
        self.pint[pos] += self.alpha * (self.since[pos] - self.pint[pos])
        self.since[pos] = 0; self.since += 1

    def act(self, env):
        q = np.clip((1 - self.alpha / 2) / self.pint, 0.01, 1.0)
        return self.tab.best_wide(q, np.maximum(self.z, 1.0))


class StaticBayes(Policy):
    """Bayes-stationary (Lariviere and Porteus, 1999, adapted to this demand model): stationary model, posterior over
    theta on a wide grid with censoring-aware likelihoods (+ optional forgetting), posterior-expected stationary cost."""

    def __init__(self, tab, n, forget=0.0, name=None):
        self.tab, self.g, self.forget = tab, tab.g, forget
        self.post = np.tile(self.g.prior_w, (n, 1))
        self.name = name or f"Bayes-stationary (f={forget})"

    def observe(self, env, info):
        I, s, g = info["I_start"], info["sales"], self.g
        full = (I > 0) & (s < I); cens = (I > 0) & (s >= I)
        if full.any():
            self.post[full] *= g.pmf_w[:, np.minimum(s[full], DMAX)].T
        if cens.any():
            self.post[cens] *= (1.0 - g.cdf_w[:, np.minimum(I[cens] - 1, DMAX)]).T
        self.post /= np.maximum(self.post.sum(1, keepdims=True), 1e-300)
        if self.forget > 0:
            self.post *= 1 - self.forget; self.post += self.forget * g.prior_w

    def act(self, env):
        return (self.post @ self.tab.C_w).argmin(1)


class HMMBayes(Policy):
    """Correctly specified regime-aware posterior; myopic rule: posterior-expected stationary cost."""
    name = "Bayes-HMM"

    def act(self, env):
        return env.hmm_target()


class BayesFixed(Policy):
    """Posterior over the SKU's parameters (from the HMM filter) + best single level under the regime process."""
    name = "Bayes-fixed"

    def __init__(self, tab):
        self.tab = tab

    def act(self, env):
        return env.fixed_target()


class BayesBlend(Policy):
    """Bayes-fixed level moved a fraction kappa towards the Bayes-HMM level, whose regime belief is propagated
    ell days ahead (ell = lead time: anticipate the regime when the order arrives). kappa, ell tuned on validation."""

    def __init__(self, kappa, ell=0):
        self.kappa, self.ell = kappa, ell
        self.name = f"Bayes-blend (k={kappa}, ahead={ell})"

    def act(self, env):
        return env.blend_target(self.kappa, self.ell)


class BayesPrebuild(Policy):
    """Bayes-blend (look-ahead) level plus expected demand above the supplier capacity over the next W days."""

    def __init__(self, kappa, ell, W):
        self.kappa, self.ell, self.W = kappa, ell, W
        self.name = f"Bayes-prebuild (k={kappa}, ahead={ell}, W={W})"

    def act(self, env):
        return env.prebuild_target(self.kappa, self.ell, self.W)


class BayesCapped(Policy):
    """Capped base-stock version of the look-ahead blend rule (capped base-stock is a strong simple heuristic for
    lost-sales systems; Xin 2021): target raised by delta, and each order capped at cmult x the posterior-mean daily
    demand expected ahead. delta and cmult tuned on validation."""

    def __init__(self, kappa, ell, delta, cmult):
        self.kappa, self.ell, self.delta, self.cmult = kappa, ell, delta, cmult
        self.name = f"Bayes-capped (k={kappa}, ahead={ell}, +{delta}, cap={cmult}xmean)"

    def act(self, env):
        return env.capped_target(self.kappa, self.ell, self.delta, self.cmult)


class SSWrap(Policy):
    """(s,S) version of any base-stock rule (for a fixed order cost): order only when IP <= S - lo, then up to S + hi."""

    def __init__(self, inner, lo, hi):
        self.inner, self.lo, self.hi = inner, lo, hi
        self.name = f"{inner.name} (s,S: -{lo}/+{hi})"

    def act(self, env):
        return ss_apply(self.inner.act(env), env.IP(), self.lo, self.hi)

    def observe(self, env, info):
        self.inner.observe(env, info)


class EWWrap(Policy):
    """Age-aware correction of a base-stock rule for perishable stock (estimated withdrawal, Broekmeulen & van
    Donselaar 2009): raise the target by the units expected to expire unsold within L + 1 days. Diagnostic only."""

    def __init__(self, inner, scale=1.0):
        self.inner, self.scale = inner, scale
        self.name = f"{inner.name} + EW"

    def act(self, env):
        S = self.inner.act(env)
        if not env.c.life:
            return S
        m = (env.post * env.g.mean_b[None]).sum((1, 2))
        ew = expected_outdating(env.A, m, env.c.L + 1)
        return S + np.rint(self.scale * ew).astype(np.int64)

    def observe(self, env, info):
        self.inner.observe(env, info)


class NNPolicy(Policy):
    def __init__(self, agent, name):
        self.agent, self.name = agent, name

    def act(self, env):
        return self.agent.act_det(env.obs())


class Planner(Policy):
    """Rollout planner: for candidate levels around a heuristic level, simulate K futures of H days sampled from the
    HMM posterior (parameters and regime) with the true calendar-dependent regime transitions, following a
    continuation rule after day one ('regime': myopic level for the simulated regime; 'fixed': best single level);
    pick the candidate with the lowest paired mean cost if it beats the heuristic level by more than zthr SE."""

    def __init__(self, tab, offsets=(-6, -4, -2, -1, 0, 1, 2, 4, 6), K=48, H=25, zthr=1.0, seed=0,
                 base_kind="hmm", cont_kind="regime", kappa=0.5, ell=0, W=0):
        self.tab, self.off, self.K, self.H, self.zthr = tab, np.array(offsets), K, H, zthr
        self.rng = np.random.default_rng(seed)
        self.base_kind, self.cont_kind, self.kappa, self.ell, self.W = base_kind, cont_kind, kappa, ell, W
        self.name = f"Rollout planner ({base_kind}/{cont_kind})"
        assert 0 in offsets

    def act(self, env):
        c, g, tab, rng = env.c, env.g, self.tab, self.rng
        n, K, H, C = env.n, self.K, self.H, len(self.off)
        bk = self.base_kind
        if bk == "hmm":
            base = env.hmm_target()
        elif bk == "fixed":
            base = env.fixed_target()
        elif bk == "prebuild":
            base = env.prebuild_target(self.kappa, self.ell, self.W)
        else:
            base = env.blend_target(self.kappa, self.ell)
        cands = np.clip(base[:, None] + self.off[None, :], 0, c.S_max)            # n x C
        flat = env.post.reshape(n, -1)
        cum = np.cumsum(flat, 1); cum /= cum[:, -1:]
        u = rng.random((n, K))
        idx = np.minimum(np.stack([np.searchsorted(cum[i], u[i]) for i in range(n)]), 2 * g.G - 1)
        zs, gs = idx // g.G, idx % g.G
        m = n * C * K
        tileC = lambda x: np.broadcast_to(x[:, None, :], (n, C, K)).reshape(-1)
        gS = tileC(gs); z = zs.copy()
        P = np.repeat(env.P, C * K, 0)
        if c.life:
            A = np.repeat(env.A, C * K, 0)
        else:
            I = np.repeat(env.onhand(), C * K, 0)
        day0 = env.day()
        total = np.zeros(m)
        for hstep in range(H):
            onh = A.sum(1) if c.life else I
            IPr = onh + P.sum(1)
            if hstep == 0:
                target = np.repeat(cands.reshape(-1), K)
            elif self.cont_kind == "regime":
                target = tab.S_reg[tileC(z), gS]
            else:
                target = tab.S_mm[gS]
            a = np.maximum(0, target - IPr)
            if c.cap:
                a = np.minimum(a, c.cap)
            P[:, c.L - 1] += a
            qz, mz = c.adj(g.Qb[gs], g.Mb[gs], z)
            d = tileC(sample_demand(rng, qz, mz, c.r))
            if c.life:
                A, s = fifo_sell(A, d)
                waste = A[:, 0].copy(); carried = A[:, 1:].sum(1)
                A[:, :-1] = A[:, 1:]; A[:, -1] = P[:, 0]
            else:
                s = np.minimum(d, I); waste = 0; carried = I - s
                I = carried + P[:, 0]
            P[:, :-1] = P[:, 1:]; P[:, -1] = 0
            total += c.h * carried + c.p * (d - s) + c.w * waste
            z = regime_step(rng, z, c.pns(day0 + hstep + 1)[:, None], c.psn(day0 + hstep + 1)[:, None])
        tot = total.reshape(n, C, K)
        ib = int(np.where(self.off == 0)[0][0])
        diff = tot - tot[:, ib:ib + 1, :]
        md = diff.mean(2); se = diff.std(2, ddof=1) / np.sqrt(K) + 1e-9
        score = np.where(md < -self.zthr * se, md, 0.0); score[:, ib] = 0.0
        return cands[np.arange(n), score.argmin(1)]


# ---------------------------------------------------------------------------------------------- runner
def run_episodes(env: Env2, pol: Policy, base, Z, D, keep_traj=False):
    c = env.c
    env.reset(base=base, Z=Z, D=D)
    n, T, W = env.n, c.T, c.warmup
    rec = {k: np.zeros((n, T)) for k in ["cost", "carried", "lost", "waste", "sales", "demand", "so", "full", "order", "S", "base", "ps", "mdc", "fixc", "qty"]}
    for t in range(T):
        if keep_traj:
            rec["ps"][:, t] = env.post[:, 1].sum(1)
        S = pol.act(env)
        cost, info = env.step(S)
        pol.observe(env, info)
        rec["cost"][:, t] = cost; rec["carried"][:, t] = info["carried"]; rec["lost"][:, t] = info["lost"]
        rec["waste"][:, t] = info["waste"]; rec["sales"][:, t] = info["sales"]; rec["demand"][:, t] = info["demand"]
        rec["so"][:, t] = info["I_start"] == 0; rec["full"][:, t] = info["full_obs"]; rec["order"][:, t] = info["order"] > 0
        rec["S"][:, t] = env.last_S; rec["base"][:, t] = env.last_base
        rec["mdc"][:, t] = info["mdc"]; rec["fixc"][:, t] = info["fixc"]; rec["qty"][:, t] = info["order"]
    sl = slice(W, T)
    zz = Z[:, sl]
    per = dict(
        cost=rec["cost"][:, sl].mean(1),
        hold=c.h * rec["carried"][:, sl].mean(1), lost=c.p * rec["lost"][:, sl].mean(1), waste=c.w * rec["waste"][:, sl].mean(1),
        markdown=rec["mdc"][:, sl].mean(1), ordering=rec["fixc"][:, sl].mean(1), waste_units=rec["waste"][:, sl].mean(1),
        fill=rec["sales"][:, sl].sum(1) / np.maximum(rec["demand"][:, sl].sum(1), 1),
        stockout_days=rec["so"][:, sl].mean(1), full_obs=rec["full"][:, sl].mean(1),
        inv=rec["carried"][:, sl].mean(1), order_days=rec["order"][:, sl].mean(1),
        cost_normal=np.array([rec["cost"][i, sl][zz[i] == 0].mean() if (zz[i] == 0).any() else np.nan for i in range(n)]),
        cost_surge=np.array([rec["cost"][i, sl][zz[i] == 1].mean() if (zz[i] == 1).any() else np.nan for i in range(n)]),
    )
    return per, (rec if keep_traj else None)


def summarize(per):
    out = {}
    for k, v in per.items():
        v = v[~np.isnan(v)]
        mean = float(v.mean()) if len(v) else float("nan")
        half_width = float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        out[k] = (mean, half_width)
    return out
