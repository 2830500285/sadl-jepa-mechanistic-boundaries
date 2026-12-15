import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Pure-NumPy Differentiable Modules (Linear, ReLU, BatchNorm1d, Adam)
# ==============================================================================

class Adam:
    def __init__(self, params, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.wd > 0 and p.ndim >= 2:
                g = g + self.wd * p
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Linear:
    def __init__(self, in_dim, out_dim, rng, bias_init=0.0, scale=1.0):
        std = scale * np.sqrt(2.0 / in_dim)
        self.W = rng.normal(0.0, std, (in_dim, out_dim)).astype(np.float64)
        self.b = np.full((out_dim,), bias_init, dtype=np.float64)
        self.x = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        self.dW = self.x.T @ dy
        self.db = np.sum(dy, axis=0)
        return dy @ self.W.T

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x > 0).astype(np.float64)
        return x * self.mask

    def backward(self, dy):
        return dy * self.mask

    def params_and_grads(self):
        return []


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5):
        self.dim = dim
        self.eps = eps
        self.gamma = np.ones((dim,), dtype=np.float64)
        self.beta = np.zeros((dim,), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.cache = None

    def forward(self, x):
        mean = np.mean(x, axis=0, keepdims=True)
        xc = x - mean
        var = np.mean(xc * xc, axis=0, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = xc * inv_std
        self.cache = (x_hat, inv_std, x.shape[0])
        return x_hat * self.gamma + self.beta

    def backward(self, dy):
        x_hat, inv_std, N = self.cache
        self.dgamma = np.sum(dy * x_hat, axis=0)
        self.dbeta = np.sum(dy, axis=0)
        dx_hat = dy * self.gamma
        dx = (inv_std / N) * (
            N * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=0, keepdims=True)
        )
        return dx

    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


class MLP:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, dy):
        for l in reversed(self.layers):
            dy = l.backward(dy)
        return dy

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.extend(l.params_and_grads())
        return out


# ==============================================================================
# 2. Metrics & Losses: VICReg Demand Regularizer + SADL Supply Regularizer
# ==============================================================================

def effective_rank(X, eps=1e-12):
    Xc = X - np.mean(X, axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    e = s * s
    total = np.sum(e)
    if total < eps:
        return 1.0
    p = e / total
    p = np.clip(p, eps, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def var_energy_ratio(X, eps=1e-12):
    Xc = X - np.mean(X, axis=0, keepdims=True)
    return float(np.sum(Xc * Xc) / (np.sum(X * X) + eps))


def vicreg_demand_loss(Z, var_weight=1.0, cov_weight=0.25, eps=1e-4):
    N, D = Z.shape
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    var = np.mean(Zc * Zc, axis=0)
    std = np.sqrt(var + eps)
    diff = np.maximum(0.0, 1.0 - std)
    var_loss = np.mean(diff * diff)

    d_std = -2.0 * diff / D
    d_var = d_std / (2.0 * std)
    dZ_var = (2.0 / N) * Zc * d_var[None, :]

    cov = (Zc.T @ Zc) / (N - 1)
    cov_off = cov.copy()
    np.fill_diagonal(cov_off, 0.0)
    cov_loss = np.sum(cov_off * cov_off) / D
    dZ_cov = (4.0 / (D * (N - 1))) * (Zc @ cov_off)

    return float(var_weight * var_loss + cov_weight * cov_loss), var_weight * dZ_var + cov_weight * dZ_cov


def sadl_supply_loss(H, Z_sg, d_loss_val, eps=1e-6):
    N, Dh = H.shape
    _, Dz = Z_sg.shape

    Zc = Z_sg - np.mean(Z_sg, axis=0, keepdims=True)
    r_Z = np.sum(Zc * Zc) / (np.sum(Z_sg * Z_sg) + eps)
    C_ZZ = (Zc.T @ Zc) / N
    tr_Z = np.trace(C_ZZ)
    tr_Z2 = np.sum(C_ZZ * C_ZZ) + eps
    q_exc = r_Z * (((tr_Z * tr_Z) / tr_Z2) / Dz)
    q_reg = float(np.exp(-min(d_loss_val, 10.0)))
    q = float(np.clip(q_reg * q_exc, eps, 1.0))

    Hc = H - np.mean(H, axis=0, keepdims=True)
    E_H_var = np.sum(Hc * Hc)
    E_H_tot = np.sum(H * H) + eps
    r_H = E_H_var / E_H_tot

    C_HH = (Hc.T @ Hc) / N
    tr_H = np.trace(C_HH)
    tr_H2 = np.sum(C_HH * C_HH) + eps
    spread_H = ((tr_H * tr_H) / tr_H2) / Dh
    k_exc = float(r_H * spread_H)

    reg = 1e-3
    A = C_HH + reg * np.eye(Dh)
    B = C_ZZ + reg * np.eye(Dz)
    C_HZ = (Hc.T @ Zc) / N
    A_inv = np.linalg.inv(A)
    B_inv = np.linalg.inv(B)
    T1 = C_HZ @ B_inv
    M = A_inv @ (T1 @ C_HZ.T)
    k_tr = float(np.clip(np.trace(M) / min(Dh, Dz), eps, 1.0))

    use_exc = (k_exc <= k_tr)
    k = max(k_exc if use_exc else k_tr, eps)
    deficit = np.log(q + eps) - np.log(k + eps)

    if deficit <= 0.0:
        return 0.0, np.zeros_like(H), {"q": q, "k": k, "active": 0.0}

    S = float(deficit * deficit)
    dS_dk = -2.0 * deficit / (k + eps)

    if use_exc:
        drH_dH = (2.0 * Hc * E_H_tot - 2.0 * H * E_H_var) / (E_H_tot * E_H_tot)
        dspread_dC = (1.0 / Dh) * (
            (2.0 * tr_H / tr_H2) * np.eye(Dh)
            - (2.0 * tr_H * tr_H / (tr_H2 * tr_H2)) * C_HH
        )
        dspread_dHc = (2.0 / N) * (Hc @ dspread_dC)
        dspread_dH = dspread_dHc - np.mean(dspread_dHc, axis=0, keepdims=True)
        dk_dH = spread_H * drH_dH + r_H * dspread_dH
    else:
        denom = float(min(Dh, Dz))
        W = T1 @ C_HZ.T
        d_CHZ = (2.0 / denom) * (A_inv @ T1)
        d_A = (-1.0 / denom) * (A_inv @ W @ A_inv)
        d_A_sym = 0.5 * (d_A + d_A.T)
        dHc = (1.0 / N) * (Zc @ d_CHZ.T) + (2.0 / N) * (Hc @ d_A_sym)
        dk_dH = dHc - np.mean(dHc, axis=0, keepdims=True)

    return S, dS_dk * dk_dH, {"q": q, "k": k, "active": 1.0}


def linear_probe_r2(H_train, Y_train, H_test, Y_test, ridge=1e-2, fp16_sim=False):
    """Ridge regression R^2. Optional fp16_sim simulates downstream half-precision / sensor noise."""
    if fp16_sim:
        H_train = H_train.astype(np.float16).astype(np.float64)
        H_test = H_test.astype(np.float16).astype(np.float64)
    Xtr = np.hstack([H_train, np.ones((H_train.shape[0], 1))])
    Xte = np.hstack([H_test, np.ones((H_test.shape[0], 1))])
    I = np.eye(Xtr.shape[1]); I[-1, -1] = 0.0
    W = np.linalg.solve(Xtr.T @ Xtr + ridge * I, Xtr.T @ Y_train)
    pred = Xte @ W
    ss_res = np.sum((Y_test - pred) ** 2, axis=0)
    ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return float(np.mean(1.0 - ss_res / ss_tot))


# ==============================================================================
# 3. Experiment 1: Single-Modality JEPA (Nonlinear 2D Physics + Aggressive LR)
# ==============================================================================

def generate_physics_dataset(n_samples=1600, obs_dim=64, seed=42):
    """
    2D falling/bouncing object + nonlinear 2-layer observation rendering + nuisance distractors.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n_samples)
    y = rng.uniform(0.0, 2.0, n_samples)
    vx = rng.uniform(-1.0, 1.0, n_samples)
    vy = rng.uniform(-1.0, 1.0, n_samples)
    s_t = np.stack([x, y, vx, vy], axis=1)

    a_t = rng.uniform(-0.5, 0.5, (n_samples, 2))
    dt = 0.2
    g = 0.98
    vx_n = np.clip(vx + a_t[:, 0] * dt, -1.5, 1.5)
    vy_n = np.clip(vy + (a_t[:, 1] - g) * dt, -2.0, 2.0)
    x_n = np.clip(x + vx_n * dt, -1.2, 1.2)
    y_n = y + vy_n * dt
    hit = y_n < 0.0
    y_n = np.where(hit, -0.7 * y_n, y_n)
    vy_n = np.where(hit, -0.7 * vy_n, vy_n)
    s_next = np.stack([x_n, y_n, vx_n, vy_n], axis=1)

    # Nonlinear 2-layer renderer + nuisance background distractors (random lighting/leaves)
    W1 = rng.normal(0.0, 1.2, (4, 32))
    b1 = rng.uniform(-1.0, 1.0, (1, 32))
    W2 = rng.normal(0.0, 0.5, (32, obs_dim))
    W_nuis = rng.normal(0.0, 0.35, (6, obs_dim))
    shared_bg = rng.normal(2.5, 0.4, (1, obs_dim))

    def render(s):
        h = np.maximum(0.0, np.sin(s @ W1 + b1))
        nuis = rng.normal(0.0, 1.0, (s.shape[0], 6)) @ W_nuis
        return h @ W2 + nuis + shared_bg

    return render(s_t), a_t, render(s_next), s_t, s_next


def run_single_jepa(seed, use_sadl=False, lam_d=0.5, lam_s=0.4, steps=400, batch_size=128, lr=2.2e-2,
                    init_state=None):
    rng = np.random.default_rng(seed)
    o_t, a_t, o_next, s_t, _ = generate_physics_dataset(n_samples=1600, obs_dim=64, seed=100 + seed % 5)
    n_tr = 1200
    o_t_tr, a_t_tr, o_n_tr, s_t_tr = o_t[:n_tr], a_t[:n_tr], o_next[:n_tr], s_t[:n_tr]
    o_t_te, s_t_te = o_t[n_tr:], s_t[n_tr:]

    # Realistic 3-layer Encoder (64 -> 48 -> 32 -> 16) where shared mean component dominates init
    enc = MLP([
        Linear(64, 48, rng, bias_init=0.4, scale=0.8),
        ReLU(),
        Linear(48, 32, rng, bias_init=0.4, scale=0.8),
        ReLU(),
        Linear(32, 16, rng, bias_init=3.0, scale=0.15),
    ])
    proj = MLP([
        Linear(16, 16, rng, bias_init=0.0, scale=1.0),
        BatchNorm1d(16),
    ])
    pred = MLP([
        Linear(18, 32, rng, bias_init=0.0, scale=1.0),
        ReLU(),
        Linear(32, 16, rng, bias_init=0.0, scale=1.0),
    ])

    if init_state is not None:
        for (p, _), saved in zip(enc.params_and_grads() + proj.params_and_grads() + pred.params_and_grads(), init_state):
            p[:] = saved.copy()

    all_pg = enc.params_and_grads() + proj.params_and_grads() + pred.params_and_grads()
    opt = Adam([p for p, _ in all_pg], lr=lr, weight_decay=1.5e-2)

    history = {"step": [], "H_var_ratio": [], "Z_var_ratio": [], "H_eff_rank": [], "r2": [], "r2_fp16": []}

    for step in range(1, steps + 1):
        idx = rng.choice(n_tr, batch_size, replace=False)
        x1, act, x2 = o_t_tr[idx], a_t_tr[idx], o_n_tr[idx]

        H2_sg = enc.forward(x2)
        Z2_sg = proj.forward(H2_sg).copy()

        H1 = enc.forward(x1)
        Z1 = proj.forward(H1)
        Z2_hat = pred.forward(np.hstack([Z1, act]))

        diff = Z2_hat - Z2_sg
        dZ2_hat = (2.0 / diff.size) * diff

        d_loss, dZ1_dem = vicreg_demand_loss(Z1)
        dZ1_task = pred.backward(dZ2_hat)[:, :16]
        dH1_from_proj = proj.backward(dZ1_task + lam_d * dZ1_dem)

        if use_sadl:
            _, dH1_sadl, _ = sadl_supply_loss(H1, Z1.copy(), d_loss)
            dH1_total = dH1_from_proj + lam_s * dH1_sadl
        else:
            dH1_total = dH1_from_proj

        enc.backward(dH1_total)
        all_pg = enc.params_and_grads() + proj.params_and_grads() + pred.params_and_grads()
        opt.step([g for _, g in all_pg])

        if step in (1, 20, 50, 100, 150, 200, 250, 300, 350, steps):
            H_tr = enc.forward(o_t_tr)
            Z_tr = proj.forward(H_tr)
            H_te = enc.forward(o_t_te)
            history["step"].append(step)
            history["H_var_ratio"].append(var_energy_ratio(H_tr))
            history["Z_var_ratio"].append(var_energy_ratio(Z_tr))
            history["H_eff_rank"].append(effective_rank(H_tr))
            history["r2"].append(linear_probe_r2(H_tr, s_t_tr, H_te, s_t_te, ridge=1e-2, fp16_sim=False))
            history["r2_fp16"].append(linear_probe_r2(H_tr, s_t_tr, H_te, s_t_te, ridge=1e-2, fp16_sim=True))

    saved_state = [p.copy() for p, _ in all_pg]
    return history, saved_state


# ==============================================================================
# 4. Experiment 2: Blogger's Multimodal "Falling Cup" (Shared vs Unique Info)
# ==============================================================================

def generate_multimodal_cup_dataset(n_samples=1600, seed=42):
    """
    Falling/bouncing cup with 3 modalities (Vision, Audio, Tactile):
      - Shared physical state s_shared (3D): height y, velocity v, impact_energy E
      - Modality-unique state u_m (3D each):
          V: cup color, horizontal x, orientation angle
          A: acoustic resonance freq, room echo, pitch timbre
          T: cup mass, surface roughness, material temperature
    Rendered through 2-layer nonlinear MLPs into 48D + nuisance distractors.
    """
    rng = np.random.default_rng(seed)

    y = rng.uniform(0.0, 2.0, n_samples)
    v = rng.uniform(-1.5, 1.5, n_samples)
    E = 0.5 * v * v + 0.98 * y
    s_t = np.stack([y, v, E], axis=1)

    dt = 0.15
    v_n = np.clip(v - 0.98 * dt, -2.0, 2.0)
    y_n = y + v_n * dt
    hit = y_n < 0.0
    y_n = np.where(hit, -0.7 * y_n, y_n)
    v_n = np.where(hit, -0.7 * v_n, v_n)
    E_n = 0.5 * v_n * v_n + 0.98 * y_n
    s_next = np.stack([y_n, v_n, E_n], axis=1)

    u_V = rng.uniform(-1.0, 1.0, (n_samples, 3))
    u_A = rng.uniform(-1.0, 1.0, (n_samples, 3))
    u_T = rng.uniform(-1.0, 1.0, (n_samples, 3))

    # Unique properties evolve slowly / persist across t -> t+1
    u_V_n = u_V + rng.normal(0.0, 0.05, u_V.shape)
    u_A_n = u_A + rng.normal(0.0, 0.05, u_A.shape)
    u_T_n = u_T + rng.normal(0.0, 0.05, u_T.shape)

    obs_dim = 48
    mods = {}
    for name, u_t, u_n in [("V", u_V, u_V_n), ("A", u_A, u_A_n), ("T", u_T, u_T_n)]:
        W1 = rng.normal(0.0, 1.1, (6, 32))
        b1 = rng.uniform(-1.0, 1.0, (1, 32))
        W2 = rng.normal(0.0, 0.5, (32, obs_dim))
        W_nuis = rng.normal(0.0, 0.25, (6, obs_dim))
        bg = rng.normal(2.5, 0.4, (1, obs_dim))

        def enc_obs(s, u):
            inp = np.hstack([s, u])
            h = np.maximum(0.0, np.sin(inp @ W1 + b1))
            nuis = rng.normal(0.0, 1.0, (s.shape[0], 6)) @ W_nuis
            return h @ W2 + nuis + bg

        mods[name] = {"o_t": enc_obs(s_t, u_t), "o_n": enc_obs(s_next, u_n), "u_t": u_t}

    return mods, s_t


def run_multimodal_jepa(seed, mode="demand_only", steps=450, batch_size=128, lr=1.5e-2):
    """
    Modes:
      - 'demand_only': Cross-modal prediction + VICReg on Z_m (no SADL)
      - 'cross_sadl':  Cross-modal prediction + VICReg on Z_m + SADL on H_m
      - 'hybrid_sadl': Cross-modal + Intra-modal temporal prediction + VICReg + SADL on H_m
    """
    rng = np.random.default_rng(seed)
    mods, s_t = generate_multimodal_cup_dataset(n_samples=1600, seed=200 + seed % 5)
    n_tr = 1200

    names = ["V", "A", "T"]
    # Tight bottleneck (latent dim = 8) so encoder must decide what to keep vs discard!
    encs, projs = {}, {}
    for m in names:
        encs[m] = MLP([
            Linear(48, 36, rng, bias_init=0.4, scale=0.8),
            ReLU(),
            Linear(36, 24, rng, bias_init=0.4, scale=0.8),
            ReLU(),
            Linear(24, 8, rng, bias_init=3.0, scale=0.15),
        ])
        projs[m] = MLP([
            Linear(8, 8, rng, bias_init=0.0, scale=1.0),
            BatchNorm1d(8),
        ])

    preds = {}
    for i in names:
        for j in names:
            preds[(i, j)] = MLP([
                Linear(8, 24, rng, bias_init=0.0, scale=1.0),
                ReLU(),
                Linear(24, 8, rng, bias_init=0.0, scale=1.0),
            ])

    def get_all_pg():
        pg = []
        for m in names:
            pg.extend(encs[m].params_and_grads())
            pg.extend(projs[m].params_and_grads())
        for k in preds:
            pg.extend(preds[k].params_and_grads())
        return pg

    all_pg = get_all_pg()
    opt = Adam([p for p, _ in all_pg], lr=lr, weight_decay=1e-2)

    use_sadl = mode in ("cross_sadl", "hybrid_sadl")
    use_intra = (mode == "hybrid_sadl")
    lam_d = 0.4
    lam_s = 0.4

    for step in range(1, steps + 1):
        idx = rng.choice(n_tr, batch_size, replace=False)

        Z_sg_t, Z_sg_n = {}, {}
        for m in names:
            Z_sg_t[m] = projs[m].forward(encs[m].forward(mods[m]["o_t"][idx])).copy()
            if use_intra:
                Z_sg_n[m] = projs[m].forward(encs[m].forward(mods[m]["o_n"][idx])).copy()

        H_cur, Z_cur = {}, {}
        for m in names:
            H_cur[m] = encs[m].forward(mods[m]["o_t"][idx])
            Z_cur[m] = projs[m].forward(H_cur[m])

        dZ_acc = {m: np.zeros_like(Z_cur[m]) for m in names}

        # Cross-modal prediction
        for i in names:
            for j in names:
                if i == j:
                    continue
                Z_hat = preds[(i, j)].forward(Z_cur[i])
                diff = Z_hat - Z_sg_t[j]
                dZ_acc[i] += preds[(i, j)].backward((2.0 / diff.size) * diff * 1.0)

        # Optional Intra-modal temporal prediction
        if use_intra:
            for m in names:
                Z_hat = preds[(m, m)].forward(Z_cur[m])
                diff = Z_hat - Z_sg_n[m]
                dZ_acc[m] += preds[(m, m)].backward((2.0 / diff.size) * diff * 1.5)

        for m in names:
            d_loss, dZ_dem = vicreg_demand_loss(Z_cur[m])
            dH_from_proj = projs[m].backward(dZ_acc[m] + lam_d * dZ_dem)
            if use_sadl:
                _, dH_sadl, _ = sadl_supply_loss(H_cur[m], Z_cur[m].copy(), d_loss)
                dH_total = dH_from_proj + lam_s * dH_sadl
            else:
                dH_total = dH_from_proj
            encs[m].backward(dH_total)

        all_pg = get_all_pg()
        opt.step([g for _, g in all_pg])

    res = {}
    for m in names:
        H_tr = encs[m].forward(mods[m]["o_t"][:n_tr])
        H_te = encs[m].forward(mods[m]["o_t"][n_tr:])
        res[m] = {
            "r2_shared": linear_probe_r2(H_tr, s_t[:n_tr], H_te, s_t[n_tr:], ridge=1e-2, fp16_sim=True),
            "r2_unique": linear_probe_r2(H_tr, mods[m]["u_t"][:n_tr], H_te, mods[m]["u_t"][n_tr:], ridge=1e-2, fp16_sim=True),
            "r2_shared_fp64": linear_probe_r2(H_tr, s_t[:n_tr], H_te, s_t[n_tr:], ridge=1e-2, fp16_sim=False),
            "r2_unique_fp64": linear_probe_r2(H_tr, mods[m]["u_t"][:n_tr], H_te, mods[m]["u_t"][n_tr:], ridge=1e-2, fp16_sim=False),
            "H_var_ratio": var_energy_ratio(H_tr),
            "H_eff_rank": effective_rank(H_tr),
        }
    return res


def main():
    t0 = time.time()
    seeds = list(range(10))
    base_hists, sadl_hists = [], []
    collapsed_states = []

    print("=== Experiment 1: Single-Modality JEPA (10 seeds, Nonlinear Physics) ===")
    for sd in seeds:
        hb, st_b = run_single_jepa(sd, use_sadl=False)
        hs, _ = run_single_jepa(sd, use_sadl=True)
        base_hists.append(hb)
        sadl_hists.append(hs)
        if hb["H_var_ratio"][-1] < 0.05 or hb["r2_fp16"][-1] < 0.35:
            collapsed_states.append((sd, hb["r2_fp16"][-1], hb["H_var_ratio"][-1], st_b))

    for label, hists in [("Demand-only", base_hists), ("Demand + SADL", sadl_hists)]:
        h_vr = np.array([h["H_var_ratio"][-1] for h in hists])
        z_vr = np.array([h["Z_var_ratio"][-1] for h in hists])
        rank = np.array([h["H_eff_rank"][-1] for h in hists])
        r2_64 = np.array([h["r2"][-1] for h in hists])
        r2_16 = np.array([h["r2_fp16"][-1] for h in hists])
        collapsed = int(np.sum((h_vr < 0.05) | (r2_16 < 0.35)))
        print(
            f"{label:14s} | Collapse: {collapsed:2d}/10 | "
            f"H var-energy: {h_vr.mean()*100:5.1f}% ± {h_vr.std()*100:4.1f}% | "
            f"Z var-energy: {z_vr.mean()*100:5.1f}% | "
            f"Eff-rank: {rank.mean():4.2f} ± {rank.std():4.2f} | "
            f"R2(fp64): {r2_64.mean():.3f} | R2(fp16): {r2_16.mean():.3f} ± {r2_16.std():.3f}"
        )

    if collapsed_states:
        print("\n--- Rescue Test (Resuming Collapsed Baseline Checkpoints) ---")
        for sd, r2_0, hvr_0, st_b in collapsed_states[:3]:
            h_cb, _ = run_single_jepa(sd + 100, use_sadl=False, steps=200, init_state=st_b)
            h_cs, _ = run_single_jepa(sd + 100, use_sadl=True, steps=200, init_state=st_b)
            print(
                f"Seed {sd}: start R2(fp16)={r2_0:.3f} (H_var={hvr_0*100:.2f}%) -> "
                f"Continue w/o SADL: R2={h_cb['r2_fp16'][-1]:.3f} (H_var={h_cb['H_var_ratio'][-1]*100:.2f}%) | "
                f"Resume +SADL: R2={h_cs['r2_fp16'][-1]:.3f} (H_var={h_cs['H_var_ratio'][-1]*100:.1f}%)"
            )

    print("\n=== Experiment 2: Multimodal 'Falling Cup' JEPA (6 seeds, Tight Bottleneck) ===")
    mm_seeds = list(range(6))
    mm_modes = ["demand_only", "cross_sadl", "hybrid_sadl"]
    mm_results = {mode: [run_multimodal_jepa(sd, mode=mode) for sd in mm_seeds] for mode in mm_modes}

    for mode in mm_modes:
        sh16 = np.mean([[r[m]["r2_shared"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        uq16 = np.mean([[r[m]["r2_unique"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        sh64 = np.mean([[r[m]["r2_shared_fp64"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        uq64 = np.mean([[r[m]["r2_unique_fp64"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        hv = np.mean([[r[m]["H_var_ratio"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        rk = np.mean([[r[m]["H_eff_rank"] for m in ("V", "A", "T")] for r in mm_results[mode]], axis=0)
        print(
            f"{mode:12s} | Shared R2(fp16/64): {sh16.mean():.3f}/{sh64.mean():.3f} | "
            f"Unique R2(fp16/64): {uq16.mean():.3f}/{uq64.mean():.3f} | "
            f"H var-energy: {hv.mean()*100:5.1f}% | Eff-rank: {rk.mean():.2f}"
        )

    # Plot 3-panel summary figure
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "sadl_verification.png")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    steps_x = base_hists[0]["step"]

    # Panel A: BN Blind Spot
    ax = axes[0]
    b_h = np.array([h["H_var_ratio"] for h in base_hists]) * 100
    b_z = np.array([h["Z_var_ratio"] for h in base_hists]) * 100
    s_h = np.array([h["H_var_ratio"] for h in sadl_hists]) * 100
    ax.plot(steps_x, b_z.mean(0), "--", color="#666666", lw=2.0, label="Baseline Projector Z (looks healthy)")
    ax.plot(steps_x, b_h.mean(0), color="#D95F02", lw=2.4, label="Baseline Encoder H (hidden collapse)")
    ax.fill_between(steps_x, np.clip(b_h.mean(0)-b_h.std(0), 0, 100), np.clip(b_h.mean(0)+b_h.std(0), 0, 100),
                    color="#D95F02", alpha=0.18)
    ax.plot(steps_x, s_h.mean(0), color="#1B9E77", lw=2.4, label="+SADL Encoder H (supply restored)")
    ax.fill_between(steps_x, np.clip(s_h.mean(0)-s_h.std(0), 0, 100), np.clip(s_h.mean(0)+s_h.std(0), 0, 100),
                    color="#1B9E77", alpha=0.18)
    ax.set_title("A. BN Blind Spot: Sample-Variation Energy", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Energy in Sample Variation (%)")
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="center right")

    # Panel B: Downstream Physics R2 (FP16 realistic precision)
    ax = axes[1]
    b_r2 = np.array([h["r2_fp16"] for h in base_hists])
    s_r2 = np.array([h["r2_fp16"] for h in sadl_hists])
    ax.plot(steps_x, b_r2.mean(0), color="#D95F02", lw=2.4, label=f"Demand-only (final R²={b_r2[:,-1].mean():.2f})")
    ax.fill_between(steps_x, np.clip(b_r2.mean(0)-b_r2.std(0), -0.1, 1.0), np.clip(b_r2.mean(0)+b_r2.std(0), -0.1, 1.0),
                    color="#D95F02", alpha=0.18)
    ax.plot(steps_x, s_r2.mean(0), color="#1B9E77", lw=2.4, label=f"+SADL (final R²={s_r2[:,-1].mean():.2f})")
    ax.fill_between(steps_x, np.clip(s_r2.mean(0)-s_r2.std(0), -0.1, 1.0), np.clip(s_r2.mean(0)+s_r2.std(0), -0.1, 1.0),
                    color="#1B9E77", alpha=0.18)
    ax.set_title("B. Single-Modality JEPA: Physics Probe R²", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Linear Probe R² (FP16 Precision)")
    ax.set_ylim(-0.05, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel C: Multimodal Cup (Shared Physics vs Modality-Unique Info)
    ax = axes[2]
    x_pos = np.arange(3)
    width = 0.34
    shared_means = [np.mean([[r[m]["r2_shared"] for m in ("V", "A", "T")] for r in mm_results[md]]) for md in mm_modes]
    shared_stds  = [np.std([np.mean([r[m]["r2_shared"] for m in ("V", "A", "T")]) for r in mm_results[md]]) for md in mm_modes]
    unique_means = [np.mean([[r[m]["r2_unique"] for m in ("V", "A", "T")] for r in mm_results[md]]) for md in mm_modes]
    unique_stds  = [np.std([np.mean([r[m]["r2_unique"] for m in ("V", "A", "T")]) for r in mm_results[md]]) for md in mm_modes]

    bars1 = ax.bar(x_pos - width/2, shared_means, width, yerr=shared_stds, capsize=4, color="#386CB0", label="Shared Physics R²")
    bars2 = ax.bar(x_pos + width/2, unique_means, width, yerr=unique_stds, capsize=4, color="#E7298A", label="Modality-Unique R²")
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, max(h, 0) + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Demand-only\n(Cross)", "+SADL\n(Cross only)", "+SADL\n(Cross + Intra)"], fontsize=9)
    ax.set_title("C. Multimodal Cup: Shared vs Unique Info", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Linear Probe R² (V / A / T)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    print(f"\nSaved figure to {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
