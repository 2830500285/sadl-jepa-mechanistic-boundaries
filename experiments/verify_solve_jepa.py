import os
import time
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Pure-NumPy Differentiable Modules
# ==============================================================================

class Adam:
    def __init__(self, params, lr=4e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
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
        self.dW += self.x.T @ dy
        self.db += np.sum(dy, axis=0)
        return dy @ self.W.T

    def zero_grad(self):
        self.dW.fill(0.0)
        self.db.fill(0.0)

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

    def zero_grad(self):
        pass

    def params_and_grads(self):
        return []


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones((dim,), dtype=np.float64)
        self.beta = np.zeros((dim,), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros((1, dim), dtype=np.float64)
        self.running_var = np.ones((1, dim), dtype=np.float64)
        self.training = True
        self.cache = None

    def forward(self, x):
        if self.training and x.shape[0] > 1:
            mean = np.mean(x, axis=0, keepdims=True)
            xc = x - mean
            var = np.mean(xc * xc, axis=0, keepdims=True)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = xc * inv_std
            self.cache = (x_hat, inv_std, x.shape[0])
            return x_hat * self.gamma + self.beta
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) * inv_std
            return x_hat * self.gamma + self.beta

    def backward(self, dy):
        x_hat, inv_std, N = self.cache
        self.dgamma += np.sum(dy * x_hat, axis=0)
        self.dbeta += np.sum(dy, axis=0)
        dx_hat = dy * self.gamma
        return (inv_std / N) * (
            N * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=0, keepdims=True)
        )

    def zero_grad(self):
        self.dgamma.fill(0.0)
        self.dbeta.fill(0.0)

    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


class MLP:
    def __init__(self, layers):
        self.layers = layers

    def set_train(self, flag=True):
        for l in self.layers:
            if isinstance(l, BatchNorm1d):
                l.training = flag

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, dy):
        for l in reversed(self.layers):
            dy = l.backward(dy)
        return dy

    def zero_grad(self):
        for l in self.layers:
            l.zero_grad()

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.extend(l.params_and_grads())
        return out


# ==============================================================================
# 2. Losses: VICReg (Rigid Gaussian) & SADL Supply Regularizer
# ==============================================================================

def vicreg_loss(Z, var_w=1.0, cov_w=0.25, eps=1e-4):
    N, D = Z.shape
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    var = np.mean(Zc * Zc, axis=0)
    std = np.sqrt(var + eps)
    diff = np.maximum(0.0, 1.0 - std)
    var_loss = np.mean(diff * diff)
    dZ_var = (2.0 / N) * Zc * ((-2.0 * diff / D) / (2.0 * std))[None, :]
    cov = (Zc.T @ Zc) / max(N - 1, 1)
    cov_off = cov.copy()
    np.fill_diagonal(cov_off, 0.0)
    cov_loss = np.sum(cov_off * cov_off) / D
    dZ_cov = (4.0 / (D * max(N - 1, 1))) * (Zc @ cov_off)
    return float(var_w * var_loss + cov_w * cov_loss), var_w * dZ_var + cov_w * dZ_cov


def sadl_supply_loss(H, Z_sg, d_loss_val=0.0, eps=1e-6):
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

    k = max(k_exc, eps)
    deficit = np.log(q + eps) - np.log(k + eps)
    if deficit <= 0.0:
        return 0.0, np.zeros_like(H)

    S = float(deficit * deficit)
    dS_dk = -2.0 * deficit / (k + eps)
    drH_dH = (2.0 * Hc * E_H_tot - 2.0 * H * E_H_var) / (E_H_tot * E_H_tot)
    dspread_dC = (1.0 / Dh) * (
        (2.0 * tr_H / tr_H2) * np.eye(Dh)
        - (2.0 * tr_H * tr_H / (tr_H2 * tr_H2)) * C_HH
    )
    dspread_dHc = (2.0 / N) * (Hc @ dspread_dC)
    dspread_dH = dspread_dHc - np.mean(dspread_dHc, axis=0, keepdims=True)
    dk_dH = spread_H * drH_dH + r_H * dspread_dH
    return S, dS_dk * dk_dH


def linear_probe_r2(H_tr, Y_tr, H_te, Y_te, ridge=1e-2):
    Xtr = np.hstack([H_tr, np.ones((H_tr.shape[0], 1))])
    Xte = np.hstack([H_te, np.ones((H_te.shape[0], 1))])
    I = np.eye(Xtr.shape[1]); I[-1, -1] = 0.0
    W = np.linalg.solve(Xtr.T @ Xtr + ridge * I, Xtr.T @ Y_tr)
    pred = Xte @ W
    ss_res = np.sum((Y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((Y_te - np.mean(Y_te, axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return float(np.mean(1.0 - ss_res / ss_tot))


# ==============================================================================
# 3. Environment: 2D Reach-Grasp with Indicator Light + Sim2Real Visual Shift
# ==============================================================================

class ReachLightEnv:
    """
    2D arm end-effector p_e reaching active block (p_A or p_B) selected by indicator light c in {-1,+1}.
    - Observation o_t (24D):
        * (p_e, p_A, p_B) + mild moving background distractors + indicator light c + shared bias
    - Decision-critical semantic vector: delta_target = p_target(c) - p_e ("应该往哪走/按哪个")
      Notice: pure forward prediction (z_t, a_t -> z_{t+1}) NEVER needs delta_target(c), because
      p_e(t+1) = p_e(t) + a_t does not depend on c! Only downstream control (INTACT) needs it!
    - Sim2Real visual shift: 35-deg camera rotation + lighting gain/bias shift.
    """
    def __init__(self, obs_dim=24, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.W_pos = rng.normal(0.0, 0.8, (6, obs_dim))
        self.W_dist = rng.normal(0.0, 0.20, (4, obs_dim))
        self.w_light = rng.normal(0.0, 0.45, (1, obs_dim))
        self.bg_sim = rng.normal(1.2, 0.25, (1, obs_dim))

        theta = np.deg2rad(35.0)
        R2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        self.R_cam = np.block([
            [R2, np.zeros((2, 2)), np.zeros((2, 2))],
            [np.zeros((2, 2)), R2, np.zeros((2, 2))],
            [np.zeros((2, 2)), np.zeros((2, 2)), R2],
        ])
        self.gain_real = rng.uniform(0.8, 1.25, (1, obs_dim))
        self.bg_real = rng.normal(-0.8, 0.4, (1, obs_dim))
        self.noise_rng = np.random.default_rng(seed + 999)

    def render(self, p_e, p_A, p_B, light_c, distractor=None, domain="sim"):
        N = p_e.shape[0]
        pos = np.hstack([p_e, p_A, p_B])
        if distractor is None:
            distractor = self.noise_rng.normal(0.0, 1.0, (N, 4))
        if domain == "real":
            pos = pos @ self.R_cam
        feat = pos @ self.W_pos + distractor @ self.W_dist + light_c @ self.w_light
        return (feat + self.bg_sim) if domain == "sim" else (feat * self.gain_real + self.bg_real)

    def collect_trajectories(self, n_trajs=60, T=16, domain="sim", seed=42):
        rng = np.random.default_rng(seed)
        o_t_l, o_n_l, a_l, d_l, delta_l, term_l = [], [], [], [], [], []
        for k in range(n_trajs):
            light_c = 1.0 if (k % 2 == 0) else -1.0
            p_e = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.8, -0.3)])
            p_A = np.array([rng.uniform(-0.85, -0.15), rng.uniform(-0.25, 0.25)])
            p_B = np.array([rng.uniform(0.15, 0.85), rng.uniform(-0.25, 0.25)])
            target = p_A if light_c > 0 else p_B
            dist_vec = rng.normal(0.0, 1.0, (1, 4))

            for t in range(T):
                delta = target - p_e
                dist = float(np.linalg.norm(delta))
                a = np.clip(0.5 * delta, -0.25, 0.25)
                p_e_next = p_e + a
                dist_next = 0.85 * dist_vec + rng.normal(0.0, 0.15, (1, 4))

                o_t = self.render(p_e[None], p_A[None], p_B[None], np.array([[light_c]]), dist_vec, domain=domain)
                o_n = self.render(p_e_next[None], p_A[None], p_B[None], np.array([[light_c]]), dist_next, domain=domain)

                o_t_l.append(o_t[0]); o_n_l.append(o_n[0]); a_l.append(a)
                d_l.append(dist); delta_l.append(delta)
                term_l.append(1.0 if (dist < 0.10 or t == T - 1) else 0.0)
                p_e = p_e_next
                dist_vec = dist_next

        return (np.array(o_t_l), np.array(o_n_l), np.array(a_l),
                np.array(d_l), np.array(delta_l), np.array(term_l))


# ==============================================================================
# 4. Models
# ==============================================================================

def build_encoder_projector(obs_dim, z_dim, rng, use_bn=True):
    enc = MLP([
        Linear(obs_dim, 64, rng, bias_init=0.1, scale=0.8),
        ReLU(),
        Linear(64, 32, rng, bias_init=1.2 if use_bn else 0.05, scale=0.6),
    ])
    proj_layers = [Linear(32, z_dim, rng, bias_init=0.0, scale=0.8)]
    if use_bn:
        proj_layers.append(BatchNorm1d(z_dim))
    proj = MLP(proj_layers)
    return enc, proj


def intact_inputs(z1, z2):
    return np.hstack([z1, z2, z2 - z1, z1 * z2])


def intact_backward(d_inp, z1, z2):
    d = z1.shape[1]
    dz1 = d_inp[:, :d] - d_inp[:, 2*d:3*d] + d_inp[:, 3*d:] * z2
    dz2 = d_inp[:, d:2*d] + d_inp[:, 2*d:3*d] + d_inp[:, 3*d:] * z1
    return dz1, dz2


def train_bc(o_t, a_t, rng, steps=1000, lr=4e-3):
    model = MLP([
        Linear(o_t.shape[1], 64, rng), ReLU(),
        Linear(64, 32, rng), ReLU(),
        Linear(32, 2, rng),
    ])
    opt = Adam([p for p, _ in model.params_and_grads()], lr=lr, weight_decay=2e-4)
    N = o_t.shape[0]
    for _ in range(steps):
        idx = rng.choice(N, min(64, N), replace=False)
        model.zero_grad()
        diff = model.forward(o_t[idx]) - a_t[idx]
        model.backward((2.0 / diff.size) * diff)
        opt.step([g for _, g in model.params_and_grads()])
    return model


def train_forward_jepa(o_t, o_n, a_t, rng, z_dim=8, steps=1000, lr=4e-3):
    enc, proj = build_encoder_projector(o_t.shape[1], z_dim, rng, use_bn=True)
    pred = MLP([Linear(z_dim + 2, 32, rng), ReLU(), Linear(32, z_dim, rng)])
    pg = enc.params_and_grads() + proj.params_and_grads() + pred.params_and_grads()
    opt = Adam([p for p, _ in pg], lr=lr, weight_decay=2e-4)
    N = o_t.shape[0]
    for _ in range(steps):
        idx = rng.choice(N, min(64, N), replace=False)
        enc.zero_grad(); proj.zero_grad(); pred.zero_grad()
        z2_sg = proj.forward(enc.forward(o_n[idx])).copy()
        h1 = enc.forward(o_t[idx])
        z1 = proj.forward(h1)
        diff = pred.forward(np.hstack([z1, a_t[idx]])) - z2_sg
        dz1_task = pred.backward((2.0 / diff.size) * diff)[:, :z_dim]
        d_loss, dz1_dem = vicreg_loss(z1)
        dh1_proj = proj.backward(dz1_task + 0.5 * dz1_dem)
        _, dh1_sadl = sadl_supply_loss(h1, z1.copy(), d_loss)
        enc.backward(dh1_proj + 0.4 * dh1_sadl)
        opt.step([g for _, g in enc.params_and_grads() + proj.params_and_grads() + pred.params_and_grads()])
    enc.set_train(False); proj.set_train(False)
    return enc, proj


def train_intact(o_t, o_n, a_t, is_term, rng, z_dim=8, variant="lyapunov_sadl2", steps=1100, lr=4e-3):
    use_bn = (variant == "gaussian_sadl1")
    enc, proj = build_encoder_projector(o_t.shape[1], z_dim, rng, use_bn=use_bn)
    actor = MLP([
        Linear(4 * z_dim, 48, rng), ReLU(),
        Linear(48, 24, rng), ReLU(),
        Linear(24, 2, rng),
    ])
    pg = enc.params_and_grads() + proj.params_and_grads() + actor.params_and_grads()
    opt = Adam([p for p, _ in pg], lr=lr, weight_decay=2e-4)
    N = o_t.shape[0]

    for _ in range(steps):
        idx = rng.choice(N, min(64, N), replace=False)
        enc.zero_grad(); proj.zero_grad(); actor.zero_grad()

        x1, x2, act, term = o_t[idx], o_n[idx], a_t[idx], is_term[idx]
        B = x1.shape[0]
        g_zero = np.zeros((B, z_dim), dtype=np.float64)

        z2 = proj.forward(enc.forward(x2))
        z2_c = z2.copy()
        h1 = enc.forward(x1)
        z1 = proj.forward(h1)

        # Call 1: Physical transition A(z1, z2_sg) -> a_t
        a_phys = actor.forward(intact_inputs(z1, z2_c))
        d_inp_p = actor.backward((2.0 / a_phys.size) * (a_phys - act) * 0.5)
        dz1_p, _ = intact_backward(d_inp_p, z1, z2_c)

        # Call 2: Canonical Origin Attractor A(z1, g=0) -> a_t
        a_goal = actor.forward(intact_inputs(z1, g_zero))
        d_inp_g = actor.backward((2.0 / a_goal.size) * (a_goal - act) * 1.0)
        dz1_g, _ = intact_backward(d_inp_g, z1, g_zero)

        dz1_total = dz1_p + dz1_g
        dz2_total = np.zeros_like(z2)

        if variant == "gaussian_sadl1":
            d_loss, dz1_reg = vicreg_loss(z1)
            dz1_total += 0.4 * dz1_reg
            dh1_proj = proj.backward(dz1_total)
            _, dh1_sadl = sadl_supply_loss(h1, z1.copy(), d_loss)
            enc.backward(dh1_proj + 0.3 * dh1_sadl)
        else:
            # SADL 2.0 + Lyapunov-INTACT (no rigid isotropic Gaussian prior!)
            term_mask = term[:, None]
            dz1_total += 0.4 * (2.0 / max(np.sum(term), 1.0)) * term_mask * z1

            # Lyapunov contraction along trajectory
            n1 = np.sqrt(np.sum(z1 * z1, axis=1, keepdims=True) + 1e-6)
            n2 = np.sqrt(np.sum(z2_c * z2_c, axis=1, keepdims=True) + 1e-6)
            non_term = (1.0 - term_mask)
            viol = np.maximum(0.0, n2 - 0.88 * n1) * non_term
            dz1_total += 0.5 * (2.0 / B) * viol * (-0.88 * z1 / n1)
            dz2_total += 0.5 * (2.0 / B) * viol * (z2_c / n2)

            # Mild variance floor only
            zc = z1 - np.mean(z1, axis=0, keepdims=True)
            if np.mean(np.sum(zc * zc, axis=1)) < 1.2:
                dz1_total += -0.2 * (2.0 / B) * zc

            dh1_proj = proj.backward(dz1_total)
            _, dh1_sadl = sadl_supply_loss(h1, z1.copy(), d_loss_val=0.05)
            enc.backward(dh1_proj + 0.25 * dh1_sadl)

            _ = proj.forward(enc.forward(x2))
            enc.backward(proj.backward(dz2_total))

        opt.step([g for _, g in enc.params_and_grads() + proj.params_and_grads() + actor.params_and_grads()])

    enc.set_train(False); proj.set_train(False)
    return enc, proj, actor


def evaluate_rollouts(env, policy_fn, n_episodes=40, domain="sim", ood_moving=False, seed=777):
    rng = np.random.default_rng(seed)
    successes = 0
    for ep in range(n_episodes):
        light_c = 1.0 if (ep % 2 == 0) else -1.0
        p_e = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.8, -0.3)])
        p_A = np.array([rng.uniform(-0.85, -0.15), rng.uniform(-0.25, 0.25)])
        p_B = np.array([rng.uniform(0.15, 0.85), rng.uniform(-0.25, 0.25)])
        drift = np.array([rng.uniform(-0.03, 0.03), rng.uniform(0.015, 0.04)])
        dist_vec = rng.normal(0.0, 1.0, (1, 4))

        reached = False
        max_steps = 30 if ood_moving else 20
        for t in range(max_steps):
            if ood_moving and t == 4:
                if light_c > 0:
                    p_A = np.array([rng.uniform(-0.6, 0.6), rng.uniform(0.65, 1.05)])
                else:
                    p_B = np.array([rng.uniform(-0.6, 0.6), rng.uniform(0.65, 1.05)])
            elif ood_moving and 4 < t <= 10:
                if light_c > 0:
                    p_A = p_A + drift
                else:
                    p_B = p_B + drift

            target = p_A if light_c > 0 else p_B
            if np.linalg.norm(p_e - target) < 0.20:
                reached = True
                break
            obs = env.render(p_e[None], p_A[None], p_B[None], np.array([[light_c]]), dist_vec, domain=domain)
            a = np.clip(policy_fn(obs)[0], -0.25, 0.25)
            p_e = p_e + a
            dist_vec = 0.85 * dist_vec + rng.normal(0.0, 0.15, (1, 4))
        if reached:
            successes += 1
    return 100.0 * successes / n_episodes


def finetune_sim2real(enc, proj, actor, o_t_r, o_n_r, a_r, term_r, mode="inverted", rng=None, steps=500, lr=4e-3):
    enc_ft = copy.deepcopy(enc)
    proj_ft = copy.deepcopy(proj)
    actor_ft = copy.deepcopy(actor)
    enc_ft.set_train(False); proj_ft.set_train(False)

    pg = actor_ft.params_and_grads() if mode == "traditional" else (enc_ft.params_and_grads() + proj_ft.params_and_grads())
    opt = Adam([p for p, _ in pg], lr=lr, weight_decay=1e-4)
    N = o_t_r.shape[0]
    z_dim = proj_ft.layers[-1].W.shape[1] if isinstance(proj_ft.layers[-1], Linear) else proj_ft.layers[-1].dim

    for _ in range(steps):
        idx = rng.choice(N, min(48, N), replace=False)
        enc_ft.zero_grad(); proj_ft.zero_grad(); actor_ft.zero_grad()
        x1, x2, act, term = o_t_r[idx], o_n_r[idx], a_r[idx], term_r[idx]
        g_zero = np.zeros((x1.shape[0], z_dim), dtype=np.float64)

        z2_c = proj_ft.forward(enc_ft.forward(x2)).copy()
        z1 = proj_ft.forward(enc_ft.forward(x1))

        a_p = actor_ft.forward(intact_inputs(z1, z2_c))
        d_inp_p = actor_ft.backward((2.0 / a_p.size) * (a_p - act) * 0.5)
        dz1_p, _ = intact_backward(d_inp_p, z1, z2_c)

        a_g = actor_ft.forward(intact_inputs(z1, g_zero))
        d_inp_g = actor_ft.backward((2.0 / a_g.size) * (a_g - act) * 1.0)
        dz1_g, _ = intact_backward(d_inp_g, z1, g_zero)

        if mode == "inverted":
            dz1_tot = dz1_p + dz1_g + 0.4 * (2.0 / max(np.sum(term), 1.0)) * term[:, None] * z1
            enc_ft.backward(proj_ft.backward(dz1_tot))
            opt.step([g for _, g in enc_ft.params_and_grads() + proj_ft.params_and_grads()])
        else:
            opt.step([g for _, g in actor_ft.params_and_grads()])

    return enc_ft, proj_ft, actor_ft


def main():
    t0 = time.time()
    seeds = list(range(5))
    z_dim = 8

    # Test 1: Decision-critical semantics R^2 (decoding p_target(c) - p_e, which requires light color!)
    sem_r2 = {"Forward-JEPA": [], "INTACT (SADL 1.0)": [], "Lyapunov-INTACT (2.0)": []}
    id_succ = {"BC (Sim)": [], "INTACT (SADL 1.0)": [], "Lyapunov-INTACT (2.0)": []}
    ood_succ = {"BC (Sim)": [], "INTACT (SADL 1.0)": [], "Lyapunov-INTACT (2.0)": []}
    lyap_corr = {"INTACT (SADL 1.0)": [], "Lyapunov-INTACT (2.0)": []}
    s2r_id = {"Zero-Shot (No FT)": [], "Freeze Up / FT Down": [], "Freeze Down / Calib Up": []}
    s2r_ood = {"Zero-Shot (No FT)": [], "Freeze Up / FT Down": [], "Freeze Down / Calib Up": []}

    for sd in seeds:
        env = ReachLightEnv(obs_dim=24, seed=10 + sd)
        o_t, o_n, a_t, dist_t, delta_t, term_t = env.collect_trajectories(n_trajs=60, T=16, domain="sim", seed=100 + sd)
        o_te, _, _, dist_te, delta_te, _ = env.collect_trajectories(n_trajs=25, T=16, domain="sim", seed=500 + sd)

        bc = train_bc(o_t, a_t, np.random.default_rng(sd + 1))
        enc_fj, proj_fj = train_forward_jepa(o_t, o_n, a_t, np.random.default_rng(sd + 2), z_dim=z_dim)
        enc_s1, proj_s1, act_s1 = train_intact(o_t, o_n, a_t, term_t, np.random.default_rng(sd + 3), z_dim=z_dim, variant="gaussian_sadl1")
        enc_s2, proj_s2, act_s2 = train_intact(o_t, o_n, a_t, term_t, np.random.default_rng(sd + 4), z_dim=z_dim, variant="lyapunov_sadl2")

        # Test 1: Linear probe R^2 on decision-critical semantic vector (p_target(light_c) - p_e)
        sem_r2["Forward-JEPA"].append(linear_probe_r2(proj_fj.forward(enc_fj.forward(o_t)), delta_t, proj_fj.forward(enc_fj.forward(o_te)), delta_te))
        sem_r2["INTACT (SADL 1.0)"].append(linear_probe_r2(proj_s1.forward(enc_s1.forward(o_t)), delta_t, proj_s1.forward(enc_s1.forward(o_te)), delta_te))
        sem_r2["Lyapunov-INTACT (2.0)"].append(linear_probe_r2(proj_s2.forward(enc_s2.forward(o_t)), delta_t, proj_s2.forward(enc_s2.forward(o_te)), delta_te))

        def make_pol(e, p, a):
            def fn(obs):
                z = p.forward(e.forward(obs))
                return a.forward(intact_inputs(z, np.zeros_like(z)))
            return fn

        # Test 2 & 3
        id_succ["BC (Sim)"].append(evaluate_rollouts(env, bc.forward, n_episodes=40, domain="sim", ood_moving=False, seed=700 + sd))
        ood_succ["BC (Sim)"].append(evaluate_rollouts(env, bc.forward, n_episodes=40, domain="sim", ood_moving=True, seed=800 + sd))

        pol_s1 = make_pol(enc_s1, proj_s1, act_s1)
        id_succ["INTACT (SADL 1.0)"].append(evaluate_rollouts(env, pol_s1, n_episodes=40, domain="sim", ood_moving=False, seed=700 + sd))
        ood_succ["INTACT (SADL 1.0)"].append(evaluate_rollouts(env, pol_s1, n_episodes=40, domain="sim", ood_moving=True, seed=800 + sd))

        pol_s2 = make_pol(enc_s2, proj_s2, act_s2)
        id_succ["Lyapunov-INTACT (2.0)"].append(evaluate_rollouts(env, pol_s2, n_episodes=40, domain="sim", ood_moving=False, seed=700 + sd))
        ood_succ["Lyapunov-INTACT (2.0)"].append(evaluate_rollouts(env, pol_s2, n_episodes=40, domain="sim", ood_moving=True, seed=800 + sd))

        z_te_s1 = proj_s1.forward(enc_s1.forward(o_te))
        z_te_s2 = proj_s2.forward(enc_s2.forward(o_te))
        lyap_corr["INTACT (SADL 1.0)"].append(float(np.corrcoef(np.linalg.norm(z_te_s1, axis=1), dist_te)[0, 1]))
        lyap_corr["Lyapunov-INTACT (2.0)"].append(float(np.corrcoef(np.linalg.norm(z_te_s2, axis=1), dist_te)[0, 1]))

        # Test 4: Sim2Real (35-deg camera rotation + lighting shift) with 8 Real trajectories
        o_r, on_r, a_r, _, _, term_r = env.collect_trajectories(n_trajs=8, T=16, domain="real", seed=900 + sd)
        s2r_id["Zero-Shot (No FT)"].append(evaluate_rollouts(env, pol_s2, n_episodes=40, domain="real", ood_moving=False, seed=940 + sd))
        s2r_ood["Zero-Shot (No FT)"].append(evaluate_rollouts(env, pol_s2, n_episodes=40, domain="real", ood_moving=True, seed=950 + sd))

        e_tr, p_tr, a_tr = finetune_sim2real(enc_s2, proj_s2, act_s2, o_r, on_r, a_r, term_r, mode="traditional", rng=np.random.default_rng(sd + 20))
        pol_tr = make_pol(e_tr, p_tr, a_tr)
        s2r_id["Freeze Up / FT Down"].append(evaluate_rollouts(env, pol_tr, n_episodes=40, domain="real", ood_moving=False, seed=940 + sd))
        s2r_ood["Freeze Up / FT Down"].append(evaluate_rollouts(env, pol_tr, n_episodes=40, domain="real", ood_moving=True, seed=950 + sd))

        e_inv, p_inv, a_inv = finetune_sim2real(enc_s2, proj_s2, act_s2, o_r, on_r, a_r, term_r, mode="inverted", rng=np.random.default_rng(sd + 20))
        pol_inv = make_pol(e_inv, p_inv, a_inv)
        s2r_id["Freeze Down / Calib Up"].append(evaluate_rollouts(env, pol_inv, n_episodes=40, domain="real", ood_moving=False, seed=940 + sd))
        s2r_ood["Freeze Down / Calib Up"].append(evaluate_rollouts(env, pol_inv, n_episodes=40, domain="real", ood_moving=True, seed=950 + sd))

    print("=== Test 1: Light-Color Decision Semantics R² (Decoding p_target(c) - p_e) ===")
    for k, v in sem_r2.items():
        print(f"  {k:24s}: R²={np.mean(v):.3f} ± {np.std(v):.3f}")

    print("\n=== Test 2 & 3: Closed-Loop Control (ID vs OOD Moving Block) & Lyapunov Cost-to-Goal ===")
    for k in id_succ:
        c_str = f" | ||z||-dist r={np.mean(lyap_corr[k]):+.3f}" if k in lyap_corr else ""
        print(f"  {k:24s}: ID={np.mean(id_succ[k]):5.1f}% ± {np.std(id_succ[k]):4.1f}% | OOD={np.mean(ood_succ[k]):5.1f}% ± {np.std(ood_succ[k]):4.1f}%{c_str}")

    print("\n=== Test 4: Sim2Real Shift (8 Real Trajs: Inverted Fine-Tuning) ===")
    for k in s2r_id:
        print(f"  {k:24s}: Real-ID={np.mean(s2r_id[k]):5.1f}% ± {np.std(s2r_id[k]):4.1f}% | Real-OOD={np.mean(s2r_ood[k]):5.1f}% ± {np.std(s2r_ood[k]):4.1f}%")

    # Plot 4-Panel Figure
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "solve_jepa_verification.png")

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Panel A: Decision-Critical Semantics (Light-Color Thought Experiment)
    ax = axes[0]
    labels_a = ["Forward\nJEPA", "INTACT\n(Gaussian)", "Lyapunov\nINTACT (2.0)"]
    means_a = [np.mean(sem_r2[k]) for k in sem_r2]
    stds_a = [np.std(sem_r2[k]) for k in sem_r2]
    bars = ax.bar(labels_a, means_a, yerr=stds_a, capsize=4, color=["#999999", "#386CB0", "#1B9E77"], width=0.58)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, max(b.get_height(), 0) + 0.03, f"{b.get_height():.2f}", ha="center", fontsize=9)
    ax.set_title("A. Light-Color Semantics\n(Linear Probe R² on Goal Vector)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Linear Probe R² (p_target(c) - p_e)")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: ID vs OOD Moving Block
    ax = axes[1]
    x = np.arange(3); w = 0.35
    keys_b = ["BC (Sim)", "INTACT (SADL 1.0)", "Lyapunov-INTACT (2.0)"]
    b1 = ax.bar(x - w/2, [np.mean(id_succ[k]) for k in keys_b], w, yerr=[np.std(id_succ[k]) for k in keys_b], capsize=3, color="#386CB0", label="ID (Table)")
    b2 = ax.bar(x + w/2, [np.mean(ood_succ[k]) for k in keys_b], w, yerr=[np.std(ood_succ[k]) for k in keys_b], capsize=3, color="#E7298A", label="OOD (Mid-Air Move)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.2, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["BC", "INTACT\n(Gaussian)", "Lyapunov\nINTACT"], fontsize=8.5)
    ax.set_title("B. Closed-Loop Control\n(ID vs OOD Mid-Air Move)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Lyapunov Cost-to-Goal Geometry
    ax = axes[2]
    n_s1 = np.linalg.norm(z_te_s1, axis=1)
    n_s2 = np.linalg.norm(z_te_s2, axis=1)
    ax.scatter(dist_te, n_s1 / (np.max(n_s1) + 1e-8), alpha=0.32, s=14, color="#D95F02",
               label=f"Gaussian Prior (r={np.mean(lyap_corr['INTACT (SADL 1.0)']):+.2f})")
    ax.scatter(dist_te, n_s2 / (np.max(n_s2) + 1e-8), alpha=0.45, s=14, color="#1B9E77",
               label=f"Lyapunov-INTACT (r={np.mean(lyap_corr['Lyapunov-INTACT (2.0)']):+.2f})")
    ax.set_title("C. Latent Geometry\n(||z_t|| vs True Cost-to-Goal)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("True Distance to Active Block")
    ax.set_ylabel("Normalized Latent Norm ||z_t||")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Inverted Fine-Tuning (Sim2Real Shift, 8 Real Trajs)
    ax = axes[3]
    keys_d = ["Zero-Shot (No FT)", "Freeze Up / FT Down", "Freeze Down / Calib Up"]
    b1 = ax.bar(x - w/2, [np.mean(s2r_id[k]) for k in keys_d], w, yerr=[np.std(s2r_id[k]) for k in keys_d], capsize=3, color="#386CB0", label="Real-ID")
    b2 = ax.bar(x + w/2, [np.mean(s2r_ood[k]) for k in keys_d], w, yerr=[np.std(s2r_ood[k]) for k in keys_d], capsize=3, color="#1B9E77", label="Real-OOD")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.2, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Zero-Shot\n(No FT)", "Freeze Up\nFT Down\n(VLA)", "Freeze Down\nCalib Up\n(Inverted)"], fontsize=8.5)
    ax.set_title("D. Sim2Real Shift (8 Trajs)\n(Inverted Fine-Tuning)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Success Rate in Real Domain (%)")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    print(f"\nSaved figure to {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
