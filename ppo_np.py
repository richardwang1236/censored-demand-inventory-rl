"""RL in numpy: PPO (discrete and Gaussian), behaviour-cloning warm start, DQN.
Written from scratch because torch / stable-baselines3 are unavailable in this environment."""
import numpy as np, time


class MLP:
    def __init__(self, din, dout, hidden, rng, out_scale=1.0):
        s1 = np.sqrt(2.0 / din); s2 = np.sqrt(2.0 / hidden)
        self.params = {"W1": rng.normal(0, s1, (din, hidden)), "b1": np.zeros(hidden),
                       "W2": rng.normal(0, s2, (hidden, hidden)), "b2": np.zeros(hidden),
                       "W3": rng.normal(0, 0.01, (hidden, dout)), "b3": np.zeros(dout)}
        self.out_scale = out_scale
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0

    def forward(self, x, cache=False):
        p = self.params
        h1 = np.tanh(x @ p["W1"] + p["b1"]); h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        out = (h2 @ p["W3"] + p["b3"]) * self.out_scale
        if cache:
            self._c = (x, h1, h2)
        return out

    def backward(self, g_out):
        x, h1, h2 = self._c; p = self.params
        g = g_out * self.out_scale
        grads = {"W3": h2.T @ g, "b3": g.sum(0)}
        dh2 = (g @ p["W3"].T) * (1 - h2 ** 2)
        grads["W2"] = h1.T @ dh2; grads["b2"] = dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * (1 - h1 ** 2)
        grads["W1"] = x.T @ dh1; grads["b1"] = dh1.sum(0)
        return grads

    def adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-5, max_norm=0.5):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        if norm > max_norm:
            grads = {k: g * (max_norm / norm) for k, g in grads.items()}
        self.step += 1
        for k in self.params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.step); vh = self.v[k] / (1 - b2 ** self.step)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other):
        for k in self.params:
            self.params[k] = other.params[k].copy()


def vin(obs, priv):
    """Critic input: observation, plus privileged features when the critic is asymmetric."""
    return obs if priv is None else np.concatenate([obs, priv], 1).astype(np.float32)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------------------ agents
class PPOAgent:
    """Discrete-action PPO agent (categorical policy)."""
    kind = "discrete"

    def __init__(self, obs_dim, n_actions, hidden=64, seed=0, v_scale=20.0, priv_dim=0):
        rng = np.random.default_rng(seed)
        self.pi = MLP(obs_dim, n_actions, hidden, rng)
        # asymmetric actor-critic: the critic may also see privileged training-time features (priv_dim > 0)
        self.vf = MLP(obs_dim + priv_dim, 1, hidden, rng, out_scale=v_scale)
        self.n_actions = n_actions; self.rng = rng; self.hidden = hidden; self.priv_dim = priv_dim

    def value(self, obs, priv=None):
        return self.vf.forward(vin(obs, priv))[:, 0]

    def act(self, obs):
        p = softmax(self.pi.forward(obs))
        u = self.rng.random(len(obs))
        a = np.minimum((p.cumsum(1) < u[:, None]).sum(1), self.n_actions - 1)
        return a, a, np.log(p[np.arange(len(a)), a] + 1e-12)

    def act_det(self, obs):
        return self.pi.forward(obs).argmax(1)

    def policy_step(self, x, a, adv, lp_old, clip, ent_coef, lr):
        B = len(a)
        p = softmax(self.pi.forward(x, cache=True))
        lp = np.log(p[np.arange(B), a] + 1e-12)
        ratio = np.exp(lp - lp_old)
        clipped = ((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip))
        coef = np.where(clipped, 0.0, -adv * ratio)
        onehot = np.zeros_like(p); onehot[np.arange(B), a] = 1
        g = coef[:, None] * (onehot - p)
        H = -(p * np.log(p + 1e-12)).sum(1)
        g += ent_coef * p * (np.log(p + 1e-12) + H[:, None])
        self.pi.adam(self.pi.backward(g / B), lr)
        return float(H.mean())

    def save(self, path):
        np.savez(path, kind="discrete", hidden=self.hidden, priv_dim=self.priv_dim, **{"pi_" + k: v for k, v in self.pi.params.items()},
                 **{"vf_" + k: v for k, v in self.vf.params.items()})

    def load(self, path):
        z = np.load(path)
        for k in self.pi.params:
            self.pi.params[k] = z["pi_" + k]; self.vf.params[k] = z["vf_" + k]


class GaussPPOAgent:
    """Continuous PPO: Gaussian over the target level S, rounded and clipped for the environment."""
    kind = "gauss"
    priv_dim = 0

    def __init__(self, obs_dim, n_actions, hidden=64, seed=0, v_scale=20.0, init_std=6.0):
        rng = np.random.default_rng(seed)
        self.S_max = n_actions - 1
        self.pi = MLP(obs_dim, 1, hidden, rng, out_scale=self.S_max / 2)
        self.pi.params["b3"][:] = 0.5  # start near the middle of the range
        self.vf = MLP(obs_dim, 1, hidden, rng, out_scale=v_scale)
        self.log_std = np.log(init_std); self._m = 0.0; self._v = 0.0; self._t = 0
        self.rng = rng; self.hidden = hidden; self.n_actions = n_actions

    def value(self, obs, priv=None):
        return self.vf.forward(obs)[:, 0]

    def _mean(self, obs, cache=False):
        return self.pi.forward(obs, cache=cache)[:, 0]

    def act(self, obs):
        m = self._mean(obs); sd = np.exp(self.log_std)
        a_raw = m + sd * self.rng.standard_normal(len(obs))
        lp = -0.5 * ((a_raw - m) / sd) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)
        return np.clip(np.rint(a_raw), 0, self.S_max).astype(np.int64), a_raw, lp

    def act_det(self, obs):
        return np.clip(np.rint(self._mean(obs)), 0, self.S_max).astype(np.int64)

    def policy_step(self, x, a_raw, adv, lp_old, clip, ent_coef, lr):
        B = len(a_raw)
        m = self._mean(x, cache=True); sd = np.exp(self.log_std)
        lp = -0.5 * ((a_raw - m) / sd) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)
        ratio = np.exp(lp - lp_old)
        clipped = ((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip))
        coef = np.where(clipped, 0.0, -adv * ratio)          # dL/dlogp
        g_mean = coef * (a_raw - m) / sd ** 2
        self.pi.adam(self.pi.backward((g_mean / B)[:, None]), lr)
        g_ls = (coef * (((a_raw - m) / sd) ** 2 - 1)).mean() - ent_coef  # entropy = log_std + c
        self._t += 1
        self._m = 0.9 * self._m + 0.1 * g_ls; self._v = 0.999 * self._v + 0.001 * g_ls ** 2
        self.log_std -= lr * (self._m / (1 - 0.9 ** self._t)) / (np.sqrt(self._v / (1 - 0.999 ** self._t)) + 1e-5)
        self.log_std = float(np.clip(self.log_std, np.log(0.3), np.log(15)))
        return float(self.log_std + 0.5 * np.log(2 * np.pi * np.e))

    def save(self, path):
        np.savez(path, kind="gauss", hidden=self.hidden, log_std=self.log_std,
                 **{"pi_" + k: v for k, v in self.pi.params.items()}, **{"vf_" + k: v for k, v in self.vf.params.items()})

    def load(self, path):
        z = np.load(path)
        self.log_std = float(z["log_std"])
        for k in self.pi.params:
            self.pi.params[k] = z["pi_" + k]; self.vf.params[k] = z["vf_" + k]


def load_agent(path, obs_dim, n_actions):
    z = np.load(path)
    kind = str(z["kind"]) if "kind" in z.files else "discrete"
    hidden = int(z["hidden"]) if "hidden" in z.files else 64
    priv_dim = int(z["priv_dim"]) if "priv_dim" in z.files else 0
    if kind == "gauss":
        ag = GaussPPOAgent(obs_dim, n_actions, hidden)
    elif kind == "dqn":
        ag = DQNAgent(obs_dim, n_actions, hidden)
    else:
        ag = PPOAgent(obs_dim, n_actions, hidden, priv_dim=priv_dim)
    ag.load(path)
    return ag


# ------------------------------------------------------------------------------ PPO
def train_ppo(env, agent, total_steps, n_steps=128, epochs=10, minibatch=1024, lr=3e-4, gamma=0.98,
              lam=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5, log_every=10, verbose=True, seed=0,
              callback=None, cb_every=25):
    rng = np.random.default_rng(seed + 1)
    n = env.n
    obs = env.reset()
    pd = getattr(agent, "priv_dim", 0)
    priv = (lambda: env.priv()) if pd else (lambda: None)
    n_iters = total_steps // (n * n_steps)
    ep_cost = np.zeros(n); ep_len = np.zeros(n); finished = []; hist = []
    t0 = time.time()
    for it in range(n_iters):
        O = np.zeros((n_steps, n, env.obs_dim), np.float32)
        A = np.zeros((n_steps, n)); LP = np.zeros((n_steps, n)); V = np.zeros((n_steps + 1, n))
        R = np.zeros((n_steps, n)); Dn = np.zeros((n_steps, n)); PR = np.zeros((n_steps, n, pd), np.float32)
        for t in range(n_steps):
            a_env, a_raw, logp = agent.act(obs)
            pr = priv()
            O[t] = obs; A[t] = a_raw; LP[t] = logp; V[t] = agent.value(obs, pr)
            if pd:
                PR[t] = pr
            obs, r, done, info = env.step(a_env)
            R[t] = r; Dn[t] = done
            ep_cost += -r * env.cfg.reward_scale; ep_len += 1
            if done.any():
                finished += list(ep_cost[done] / ep_len[done]); ep_cost[done] = 0; ep_len[done] = 0
        V[n_steps] = agent.value(obs, priv())
        adv = np.zeros((n_steps, n)); last = 0
        for t in reversed(range(n_steps)):
            nonterm = 1.0 - Dn[t]
            delta = R[t] + gamma * V[t + 1] * nonterm - V[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + V[:n_steps]
        Of = O.reshape(-1, env.obs_dim); Af = A.ravel(); LPf = LP.ravel(); ADf = adv.ravel(); RTf = ret.ravel()
        Vin = vin(Of, PR.reshape(-1, pd) if pd else None)
        if agent.kind == "discrete":
            Af = Af.astype(np.int64)
        ADf = (ADf - ADf.mean()) / (ADf.std() + 1e-8)
        N = len(Af); H = 0.0
        for ep in range(epochs):
            perm = rng.permutation(N)
            for s in range(0, N, minibatch):
                idx = perm[s:s + minibatch]; B = len(idx)
                H = agent.policy_step(Of[idx], Af[idx], ADf[idx], LPf[idx], clip, ent_coef, lr)
                v = agent.vf.forward(Vin[idx], cache=True)[:, 0]
                agent.vf.adam(agent.vf.backward((vf_coef * 2 * (v - RTf[idx]) / B)[:, None]), lr)
        if callback is not None and (it % cb_every == 0 or it == n_iters - 1):
            callback(it, agent)
        if finished:
            hist.append((it * n * n_steps, float(np.mean(finished[-200:]))))
        if verbose and (it % log_every == 0 or it == n_iters - 1):
            m = np.mean(finished[-200:]) if finished else float("nan")
            print(f"iter {it:4d}/{n_iters} steps {(it+1)*n*n_steps:8d} mean ep cost/day {m:7.3f} entropy {H:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return hist


# ------------------------------------------------------------------------------ behaviour cloning warm start
def bc_pretrain(env, agent, teacher_fn, n_steps=1500, epochs=30, lr=1e-3, gamma=0.98, eps=0.1, verbose=True, smooth_sd=0.0):
    """Collect (obs, teacher action, reward) by running the teacher (with eps-random actions for coverage),
    then fit the policy by cross-entropy to the teacher's action and the value net to discounted returns."""
    rng = np.random.default_rng(0)
    n = env.n
    obs = env.reset()
    pd = getattr(agent, "priv_dim", 0)
    O, A, R, D, PR = [], [], [], [], []
    for t in range(n_steps):
        if pd:
            PR.append(env.priv())
        a_t = teacher_fn(env)
        a_exec = a_t.copy()
        rnd = rng.random(n) < eps
        a_exec[rnd] = rng.integers(0, env.n_actions, rnd.sum())
        O.append(obs); A.append(a_t)
        obs, r, done, _ = env.step(a_exec)
        R.append(r); D.append(done)
    O = np.stack(O); A = np.stack(A); R = np.stack(R); D = np.stack(D)
    # discounted returns per env stream (bootstrap tail with 0)
    G = np.zeros_like(R); last = np.zeros(n)
    for t in reversed(range(n_steps)):
        last = R[t] + gamma * last * (1 - D[t]); G[t] = last
    Of = O.reshape(-1, env.obs_dim); Af = A.ravel().astype(np.int64); Gf = G.ravel()
    Vin = vin(Of, np.stack(PR).reshape(-1, pd) if pd else None)
    N = len(Af); t0 = time.time()
    # optional label smoothing: Gaussian kernel around the teacher action keeps the warm-started policy stochastic
    # (a one-hot fit gives ~zero entropy, and PPO then never explores away from the teacher)
    if smooth_sd > 0:
        acts = np.arange(env.n_actions)
        kern = np.exp(-0.5 * ((acts[None, :] - acts[:, None]) / smooth_sd) ** 2); kern /= kern.sum(1, keepdims=True)
    for ep in range(epochs):
        perm = rng.permutation(N); tot = 0; acc = 0
        for s in range(0, N, 1024):
            idx = perm[s:s + 1024]; B = len(idx)
            logits = agent.pi.forward(Of[idx], cache=True); p = softmax(logits)
            if smooth_sd > 0:
                onehot = kern[Af[idx]]
            else:
                onehot = np.zeros_like(p); onehot[np.arange(B), Af[idx]] = 1
            agent.pi.adam(agent.pi.backward((p - onehot) / B), lr)
            tot += -np.log(p[np.arange(B), Af[idx]] + 1e-12).sum(); acc += (logits.argmax(1) == Af[idx]).sum()
            v = agent.vf.forward(Vin[idx], cache=True)[:, 0]
            agent.vf.adam(agent.vf.backward((2 * (v - Gf[idx]) / B)[:, None]), lr)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"BC epoch {ep:3d} CE {tot/N:.3f} acc {acc/N:.3f} ({time.time()-t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------ DQN
class DQNAgent:
    kind = "dqn"

    def __init__(self, obs_dim, n_actions, hidden=64, seed=0, q_scale=30.0):
        rng = np.random.default_rng(seed)
        self.q = MLP(obs_dim, n_actions, hidden, rng, out_scale=q_scale)
        self.q_targ = MLP(obs_dim, n_actions, hidden, rng, out_scale=q_scale); self.q_targ.copy_from(self.q)
        self.n_actions = n_actions; self.rng = rng; self.hidden = hidden

    def act_det(self, obs):
        return self.q.forward(obs).argmax(1)

    def save(self, path):
        np.savez(path, kind="dqn", hidden=self.hidden, **{"pi_" + k: v for k, v in self.q.params.items()})

    def load(self, path):
        z = np.load(path)
        for k in self.q.params:
            self.q.params[k] = z["pi_" + k]
        self.q_targ.copy_from(self.q)


def train_dqn(env, agent, total_steps, buffer_size=300_000, batch=256, lr=3e-4, gamma=0.98, eps_start=1.0,
              eps_end=0.05, eps_frac=0.4, target_every=1000, grad_per_step=2, warmup=5000, log_every=2000, seed=0):
    rng = np.random.default_rng(seed + 1)
    n = env.n; obs = env.reset()
    Ob = np.zeros((buffer_size, env.obs_dim), np.float32); Ab = np.zeros(buffer_size, np.int64)
    Rb = np.zeros(buffer_size, np.float32); O2b = np.zeros((buffer_size, env.obs_dim), np.float32); Db = np.zeros(buffer_size, np.float32)
    ptr = 0; size = 0; steps = 0; gsteps = 0
    ep_cost = np.zeros(n); ep_len = np.zeros(n); finished = []; hist = []; t0 = time.time(); it = 0
    while steps < total_steps:
        eps = max(eps_end, eps_start - (eps_start - eps_end) * steps / (eps_frac * total_steps))
        a = agent.q.forward(obs).argmax(1)
        rnd = rng.random(n) < eps
        a[rnd] = rng.integers(0, agent.n_actions, rnd.sum())
        obs2, r, done, _ = env.step(a)
        idx = (ptr + np.arange(n)) % buffer_size
        Ob[idx] = obs; Ab[idx] = a; Rb[idx] = r; O2b[idx] = obs2; Db[idx] = done
        ptr = (ptr + n) % buffer_size; size = min(size + n, buffer_size); steps += n
        ep_cost += -r * env.cfg.reward_scale; ep_len += 1
        if done.any():
            finished += list(ep_cost[done] / ep_len[done]); ep_cost[done] = 0; ep_len[done] = 0
        obs = obs2
        if size >= warmup:
            for _ in range(grad_per_step):
                bi = rng.integers(0, size, batch)
                q_next_online = agent.q.forward(O2b[bi]).argmax(1)          # double DQN
                q_next = agent.q_targ.forward(O2b[bi])[np.arange(batch), q_next_online]
                target = Rb[bi] + gamma * (1 - Db[bi]) * q_next
                q = agent.q.forward(Ob[bi], cache=True)
                qa = q[np.arange(batch), Ab[bi]]
                err = qa - target
                g = np.zeros_like(q); g[np.arange(batch), Ab[bi]] = np.clip(err, -1, 1) / batch  # Huber gradient
                agent.q.adam(agent.q.backward(g), lr, max_norm=10.0)
                gsteps += 1
                if gsteps % target_every == 0:
                    agent.q_targ.copy_from(agent.q)
        it += 1
        if it % log_every == 0 or steps >= total_steps:
            m = np.mean(finished[-200:]) if finished else float("nan")
            hist.append((steps, float(m)))
            print(f"steps {steps:8d} eps {eps:.2f} mean ep cost/day {m:7.3f} ({time.time()-t0:.0f}s)", flush=True)
    return hist
