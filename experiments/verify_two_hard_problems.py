import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Pure-NumPy Differentiable Modules & SADL
# ==============================================================================

class Adam:
    def __init__(self, params, lr=5e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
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


def sadl_supply_loss(H, Z_sg, d_loss_val=0.05, eps=1e-6):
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


def var_energy_ratio(X, eps=1e-12):
    Xc = X - np.mean(X, axis=0, keepdims=True)
    return float(np.sum(Xc * Xc) / (np.sum(X * X) + eps))


def intact_inputs(z1, z2):
    return np.hstack([z1, z2, z2 - z1, z1 * z2])


def intact_backward(d_inp, z1, z2):
    d = z1.shape[1]
    dz1 = d_inp[:, :d] - d_inp[:, 2*d:3*d] + d_inp[:, 3*d:] * z2
    dz2 = d_inp[:, d:2*d] + d_inp[:, 2*d:3*d] + d_inp[:, 3*d:] * z1
    return dz1, dz2


# ==============================================================================
# HARD PROBLEM 1: Action-Free Video-Native Multimodal Alignment (No Gaussian, No InfoNCE!)
# ==============================================================================
# 8 physical video transition events (e.g., push left/right/up/down, rotate CW/CCW, lift/drop):
#   s_t in R^4 -> event y applies physical displacement delta_y in R^4 -> s_{t+1} = s_t + delta_y
#   Video frames v_t, v_{t+1} in R^48: noisy nonlinear rendering of s_t, s_{t+1} + strong shared bias!
#   Text t_y in R^8: clean discrete label describing the transition event y (NO robot action labels!).
#
# Compare 4 Decoder-Free, InfoNCE-Free approaches:
#   1. Static SADL 2.0 (Naive): MSE(z_v, z_text) only, no Gaussian, no Transition (fails!)
#   2. SADL 1.0 (Rigid Gaussian): Static MSE + VICReg Gaussian + SADL
#   3. Action-Free Transition-INTACT (Lang = Latent Action, No Gaussian, No InfoNCE!):
#        - Forward Transition:  F(z_{v,t}, z_text) -> z_{v,t+1}
#        - Inverse Transition:  I(z_{v,t}, z_{v,t+1}) -> z_text   (INTACT 4-slot operator!)
#        - Plus SADL supply guard on H_v (ZERO Gaussian prior on Z, ZERO InfoNCE!)
#   4. Reference: InfoNCE Contrastive + SADL (upper bound reference)

def run_hard_problem_1(seeds=5):
    modes = [
        "Static SADL 2.0\n(No Gauss/Trans)",
        "SADL 1.0\n(Rigid Gaussian)",
        "Action-Free INTACT\n(+SADL, No Gauss)",
        "InfoNCE Reference\n(+SADL)",
    ]
    res = {m: {"acc": [], "vid_var": []} for m in modes}

    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        n_cls = 8
        # 8 distinct physical transition vectors in 4D state space
        angles = np.linspace(0, 2 * np.pi, n_cls, endpoint=False)
        deltas = np.stack([
            np.cos(angles), np.sin(angles),
            np.cos(2 * angles) * 0.7, np.sin(2 * angles) * 0.7
        ], axis=1)  # (8, 4)

        W_v1 = rng.normal(0.0, 0.8, (4, 48))
        W_v2 = rng.normal(0.0, 0.35, (4, 48))
        bg_v = rng.normal(3.0, 0.4, (1, 48))

        def sample_clips(n, r):
            s1 = r.uniform(-1.0, 1.0, (n, 4))
            y = r.integers(0, n_cls, size=n)
            s2 = s1 + deltas[y]
            v1 = s1 @ W_v1 + 0.3 * np.tanh(s1 @ W_v2) + r.normal(0.0, 0.55, (n, 48)) + bg_v
            v2 = s2 @ W_v1 + 0.3 * np.tanh(s2 @ W_v2) + r.normal(0.0, 0.55, (n, 48)) + bg_v
            txt = np.eye(n_cls)[y]
            return v1, v2, txt, y

        v1_tr, v2_tr, t_tr, y_tr = sample_clips(600, rng)
        v1_te, v2_te, t_te, y_te = sample_clips(200, rng)
        z_dim = 8

        for mode in modes:
            mrng = np.random.default_rng(200 + sd)
            use_bn = (mode == "SADL 1.0\n(Rigid Gaussian)")
            enc_v = MLP([Linear(48, 40, mrng, bias_init=0.3), ReLU(), Linear(40, 20, mrng, bias_init=2.5, scale=0.2)])
            proj_v = MLP([Linear(20, z_dim, mrng)] + ([BatchNorm1d(z_dim)] if use_bn else []))
            enc_t = MLP([Linear(n_cls, 16, mrng), ReLU(), Linear(16, z_dim, mrng)])
            # Relational operators for Action-Free INTACT (text = latent action!)
            inv_op = MLP([Linear(4 * z_dim, 32, mrng), ReLU(), Linear(32, z_dim, mrng)])
            fwd_op = MLP([Linear(2 * z_dim, 32, mrng), ReLU(), Linear(32, z_dim, mrng)])

            pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_t.params_and_grads()
            if "INTACT" in mode:
                pg += inv_op.params_and_grads() + fwd_op.params_and_grads()
            opt = Adam([p for p, _ in pg], lr=8e-3, weight_decay=2e-3)

            for _ in range(550):
                idx = mrng.choice(len(v1_tr), 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); enc_t.zero_grad()
                inv_op.zero_grad(); fwd_op.zero_grad()

                x1, x2, tx = v1_tr[idx], v2_tr[idx], t_tr[idx]
                B = len(x1)

                hv1 = enc_v.forward(x1); zv1 = proj_v.forward(hv1)
                hv1_c, zv1_c = hv1.copy(), zv1.copy()
                hv2 = enc_v.forward(x2); zv2 = proj_v.forward(hv2)
                hv2_c, zv2_c = hv2.copy(), zv2.copy()
                zt = enc_t.forward(tx)
                zt_c = zt.copy()

                # Re-run forward on x1 so cache matches x1 if needed, we'll handle x1/x2 cleanly
                if mode == "Static SADL 2.0\n(No Gauss/Trans)":
                    # Static alignment of (zv2 - zv1) -> zt without strong Gaussian or Transition operator
                    dv = zv2_c - zv1_c
                    diff_v = dv - zt_c
                    diff_t = zt - dv.copy()
                    dzv2 = (2.0 / diff_v.size) * diff_v
                    dzv1 = -dzv2
                    dzt = (2.0 / diff_t.size) * diff_t
                    # Mild scale floor on zt only
                    ztc = zt - np.mean(zt, axis=0, keepdims=True)
                    if np.mean(np.sum(ztc * ztc, axis=1)) < 1.0:
                        dzt += -0.2 * (2.0 / B) * ztc

                    # Backward x2
                    dh2 = proj_v.backward(dzv2)
                    _, dh2_s = sadl_supply_loss(hv2_c, zv2_c, d_loss_val=0.05)
                    enc_v.backward(dh2 + 0.4 * dh2_s)
                    # Backward x1
                    _ = proj_v.forward(enc_v.forward(x1))
                    dh1 = proj_v.backward(dzv1)
                    _, dh1_s = sadl_supply_loss(hv1_c, zv1_c, d_loss_val=0.05)
                    enc_v.backward(dh1 + 0.4 * dh1_s)
                    enc_t.backward(dzt)

                elif mode == "SADL 1.0\n(Rigid Gaussian)":
                    dv = zv2_c - zv1_c
                    diff_v = dv - zt_c
                    diff_t = zt - dv.copy()
                    d_loss2, dzv2_r = vicreg_loss(zv2_c)
                    _, dzt_r = vicreg_loss(zt)
                    dzv2 = (2.0 / diff_v.size) * diff_v + 0.5 * dzv2_r
                    dzv1 = -(2.0 / diff_v.size) * diff_v
                    dzt = (2.0 / diff_t.size) * diff_t + 0.5 * dzt_r

                    dh2 = proj_v.backward(dzv2)
                    _, dh2_s = sadl_supply_loss(hv2_c, zv2_c, d_loss2)
                    enc_v.backward(dh2 + 0.4 * dh2_s)
                    _ = proj_v.forward(enc_v.forward(x1))
                    d_loss1, dzv1_r = vicreg_loss(zv1_c)
                    dh1 = proj_v.backward(dzv1 + 0.5 * dzv1_r)
                    _, dh1_s = sadl_supply_loss(hv1_c, zv1_c, d_loss1)
                    enc_v.backward(dh1 + 0.4 * dh1_s)
                    enc_t.backward(dzt)

                elif "INTACT" in mode:
                    # Action-Free Transition-INTACT:
                    # 1. Inverse dynamics: I(zv1, zv2) -> zt  (text = latent action!)
                    # 2. Forward dynamics: F(zv1, zt)  -> zv2 (predict next video latent from text!)
                    # 3. Text geometry anchor: non-Gaussian unit-norm repulsion ONLY among the 8 text prototypes
                    #    (NO isotropic Gaussian on video Z, NO InfoNCE batch negatives!)
                    zt_hat = inv_op.forward(intact_inputs(zv1_c, zv2_c))
                    diff_inv = zt_hat - zt_c
                    d_inp_inv = inv_op.backward((2.0 / diff_inv.size) * diff_inv * 1.0)
                    dzv1_inv, dzv2_inv = intact_backward(d_inp_inv, zv1_c, zv2_c)

                    # Also pull zt toward sg(zt_hat) lightly, while keeping text prototypes well-separated
                    dzt_align = (2.0 / diff_inv.size) * (zt - zt_hat.copy()) * 0.25

                    # Forward dynamics: F(zv1, zt) -> zv2_sg
                    zv2_hat = fwd_op.forward(np.hstack([zv1_c, zt]))
                    diff_fwd = zv2_hat - zv2_c
                    d_fwd_in = fwd_op.backward((2.0 / diff_fwd.size) * diff_fwd * 1.0)
                    dzv1_fwd = d_fwd_in[:, :z_dim]
                    dzt_fwd = d_fwd_in[:, z_dim:]

                    # Mild non-Gaussian dispersion on text prototypes (maximize pairwise distance if < 1.5)
                    # Note: computed ONLY on the 8 fixed text tokens, NOT batch contrastive pairs!
                    all_t_proto = enc_t.forward(np.eye(n_cls))
                    # Actually apply lightweight variance floor on zt batch without Gaussian cov forcing
                    zt_norm = np.sqrt(np.sum(zt * zt, axis=1, keepdims=True) + 1e-6)
                    # Pull zt to unit sphere ||zt|| = 1 + repel mean toward 0 (non-Gaussian!)
                    dzt_sphere = 0.3 * (2.0 / B) * (zt_norm - 1.0) * (zt / zt_norm)
                    dzt_center = 0.2 * (2.0 / B) * np.mean(zt, axis=0, keepdims=True) * np.ones_like(zt)
                    # Repel distinct text embeddings in batch softly (only based on text-text similarity, zero video negatives)
                    zt_u = zt / zt_norm
                    sim = zt_u @ zt_u.T  # B x B
                    same = (tx @ tx.T) > 0.5
                    # Push apart different text tokens (structural prior on vocabulary only)
                    mask_diff = (~same).astype(np.float64)
                    d_sim = 0.4 * mask_diff * np.maximum(0.0, sim + 0.15) / max(np.sum(mask_diff), 1.0)
                    dzt_u = 2.0 * (d_sim @ zt_u)
                    dzt_rep = (dzt_u - np.sum(dzt_u * zt_u, axis=1, keepdims=True) * zt_u) / zt_norm

                    dzt_total = dzt_align + dzt_fwd + dzt_sphere + dzt_center + dzt_rep

                    # Backward x2
                    dh2 = proj_v.backward(dzv2_inv)
                    _, dh2_s = sadl_supply_loss(hv2_c, zv2_c, d_loss_val=0.05)
                    enc_v.backward(dh2 + 0.4 * dh2_s)
                    # Backward x1
                    _ = proj_v.forward(enc_v.forward(x1))
                    dh1 = proj_v.backward(dzv1_inv + dzv1_fwd)
                    _, dh1_s = sadl_supply_loss(hv1_c, zv1_c, d_loss_val=0.05)
                    enc_v.backward(dh1 + 0.4 * dh1_s)
                    # Backward text
                    _ = enc_t.forward(tx)
                    enc_t.backward(dzt_total)

                else:
                    # InfoNCE Contrastive Reference (CLIP-style on dv = zv2 - zv1 vs zt)
                    dv = zv2_c - zv1_c
                    dv_n = np.sqrt(np.sum(dv * dv, axis=1, keepdims=True) + 1e-6)
                    zt_n = np.sqrt(np.sum(zt * zt, axis=1, keepdims=True) + 1e-6)
                    u_v = dv / dv_n
                    u_t = zt / zt_n
                    temp = 0.15
                    logits = (u_v @ u_t.T) / temp  # B x B
                    # Symmetric cross-entropy over diagonal
                    def softmax_rows(M):
                        Ms = M - np.max(M, axis=1, keepdims=True)
                        e = np.exp(Ms)
                        return e / np.sum(e, axis=1, keepdims=True)
                    P_v2t = softmax_rows(logits)
                    P_t2v = softmax_rows(logits.T)
                    eye = np.eye(B)
                    d_logits = 0.5 * ((P_v2t - eye) + (P_t2v - eye).T) / (B * temp)
                    du_v = d_logits @ u_t
                    du_t = d_logits.T @ u_v
                    ddv = (du_v - np.sum(du_v * u_v, axis=1, keepdims=True) * u_v) / dv_n
                    dzt = (du_t - np.sum(du_t * u_t, axis=1, keepdims=True) * u_t) / zt_n

                    dh2 = proj_v.backward(ddv)
                    _, dh2_s = sadl_supply_loss(hv2_c, zv2_c, d_loss_val=0.05)
                    enc_v.backward(dh2 + 0.4 * dh2_s)
                    _ = proj_v.forward(enc_v.forward(x1))
                    dh1 = proj_v.backward(-ddv)
                    _, dh1_s = sadl_supply_loss(hv1_c, zv1_c, d_loss_val=0.05)
                    enc_v.backward(dh1 + 0.4 * dh1_s)
                    enc_t.backward(dzt)

                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_t.params_and_grads()
                if "INTACT" in mode:
                    pg += inv_op.params_and_grads() + fwd_op.params_and_grads()
                opt.step([g for _, g in pg])

            enc_v.set_train(False); proj_v.set_train(False)
            hv1_te = enc_v.forward(v1_te); zv1_te = proj_v.forward(hv1_te)
            hv2_te = enc_v.forward(v2_te); zv2_te = proj_v.forward(hv2_te)
            zt_proto = enc_t.forward(np.eye(n_cls))

            if "INTACT" in mode:
                pred_zt = inv_op.forward(intact_inputs(zv1_te, zv2_te))
                dists = np.sum((pred_zt[:, None, :] - zt_proto[None, :, :]) ** 2, axis=2)
            elif "InfoNCE" in mode:
                dv = zv2_te - zv1_te
                dv = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6)
                tp = zt_proto / (np.linalg.norm(zt_proto, axis=1, keepdims=True) + 1e-6)
                dists = -(dv @ tp.T)
            else:
                dv = zv2_te - zv1_te
                dists = np.sum((dv[:, None, :] - zt_proto[None, :, :]) ** 2, axis=2)

            acc = 100.0 * np.mean(np.argmin(dists, axis=1) == y_te)
            res[mode]["acc"].append(acc)
            res[mode]["vid_var"].append(var_energy_ratio(hv1_te) * 100.0)

    return res


# ==============================================================================
# HARD PROBLEM 2: Open Compositional Zero-Shot Language Generalization ("Blue Square")
# ==============================================================================
# Compare 3 language prior designs on the EXACT held-out "Blue Square" task:
#   1. From Scratch (No Prior): E_L trained from scratch on 3 commands (our previous 19% fail)
#   2. Frozen Compositional LLM Prior: E_L is frozen with vector-arithmetic geometry
#        g(Blue Square) = g(Blue Circle) + g(Red Square) - g(Red Circle)
#      AND Vision calibrates into that frozen language space!
#   3. Frozen Compositional Prior + Attribute-Factorized Goal Subspace:
#      Vision projects into (state_subspace, attribute_subspace) where attribute coordinates
#      linearly match the frozen compositional language axes + Lyapunov-INTACT!

def run_hard_problem_2(seeds=5):
    modes = [
        "1. No Prior\n(From Scratch)",
        "2. Frozen LLM Prior\n(Compositional g)",
        "3. Frozen LLM Prior\n+ Factorized Align",
    ]
    res = {m: {"seen": [], "zeroshot": [], "steer_zs": []} for m in modes}

    # Compositional attributes: (color in {-1,+1}, shape in {-1,+1})
    attrs = np.array([
        [-1.0, -1.0],  # 0: Red Circle
        [-1.0, +1.0],  # 1: Red Square
        [+1.0, -1.0],  # 2: Blue Circle
        [+1.0, +1.0],  # 3: Blue Square (HELD OUT!)
    ])
    cmd_bow = np.array([
        [1, 0, 1, 0],
        [1, 0, 0, 1],
        [0, 1, 1, 0],
        [0, 1, 0, 1],
    ], dtype=np.float64)

    for sd in range(seeds):
        rng = np.random.default_rng(300 + sd)
        W_vis = rng.normal(0.0, 0.7, (10, 20))
        bg = rng.normal(1.0, 0.2, (1, 20))

        def render_scene(p_e, objs):
            return np.concatenate([p_e, objs.reshape(-1)])[None, :] @ W_vis + bg

        # Collect 60 training trajectories ONLY on {0, 1, 2}; NEVER 3 ("Blue Square")!
        o_t_l, o_n_l, tid_l, a_l, term_l, pe_l = [], [], [], [], [], []
        for k in range(60):
            tid = k % 3
            base_objs = np.array([[-0.7, -0.7], [-0.7, 0.7], [0.7, -0.7], [0.7, 0.7]])
            objs = base_objs + rng.uniform(-0.20, 0.20, (4, 2))
            p_e = rng.uniform(-0.9, 0.9, (2,))
            target = objs[tid]
            for t in range(14):
                delta = target - p_e
                dist = np.linalg.norm(delta)
                a = np.clip(0.5 * delta, -0.25, 0.25)
                p_e_n = p_e + a
                o_t_l.append(render_scene(p_e, objs)[0])
                o_n_l.append(render_scene(p_e_n, objs)[0])
                tid_l.append(tid)
                a_l.append(a)
                term_l.append(1.0 if (dist < 0.12 or t == 13) else 0.0)
                pe_l.append(p_e.copy())
                p_e = p_e_n

        o_t, o_n, tids, a_t, term = map(np.array, (o_t_l, o_n_l, tid_l, a_l, term_l))
        N = len(o_t)
        z_dim = 8

        # Pretrained compositional LLM embedding table (orthogonal linear map of attributes -> R^8):
        # Satisfies exact vector arithmetic: e(Blue Square) = e(Blue Circle) + e(Red Square) - e(Red Circle)!
        Q_llm, _ = np.linalg.qr(rng.normal(0.0, 1.0, (z_dim, 2)))  # (8, 2) orthonormal columns
        llm_embs = (attrs @ Q_llm.T) * 1.2  # (4, 8) frozen pretrained language attractors!

        for mode in modes:
            mrng = np.random.default_rng(400 + sd)
            enc_v = MLP([Linear(20, 48, mrng, bias_init=0.2), ReLU(), Linear(48, 24, mrng, bias_init=0.1)])
            proj_v = MLP([Linear(24, z_dim, mrng)])
            enc_l = MLP([Linear(4, z_dim, mrng)])  # used only in mode 1
            actor = MLP([Linear(4 * z_dim, 48, mrng), ReLU(), Linear(48, 24, mrng), ReLU(), Linear(24, 2, mrng)])

            if mode == modes[0]:
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
            elif mode == modes[1]:
                # Frozen LLM prior: g = llm_embs[tid], only train Vision + Actor!
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()
            else:
                # Mode 3: Frozen LLM prior + Linear-equivariant Vision projection (affine encoder -> Z)
                # + shared INTACT operator that acts ONLY on difference (z - g) so policy is translation-equivariant!
                enc_v = MLP([Linear(20, 24, mrng, bias_init=0.0)])  # linear/smooth equivariant backbone
                proj_v = MLP([Linear(24, z_dim, mrng, bias_init=0.0)])
                actor = MLP([Linear(z_dim, 32, mrng), ReLU(), Linear(32, 2, mrng)])  # acts on (z_anchor - z_t)!
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()

            opt = Adam([p for p, _ in pg], lr=4e-3, weight_decay=2e-4)

            for _ in range(1000):
                idx = mrng.choice(N, 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); enc_l.zero_grad(); actor.zero_grad()
                x1, x2, ti, act, tm = o_t[idx], o_n[idx], tids[idx], a_t[idx], term[idx]
                B = len(x1)
                t_mask = tm[:, None]

                z2 = proj_v.forward(enc_v.forward(x2)); z2_c = z2.copy()
                h1 = enc_v.forward(x1); z1 = proj_v.forward(h1)

                if mode == modes[0]:
                    g = enc_l.forward(cmd_bow[ti]); g_sg = g.copy()
                else:
                    g = llm_embs[ti]; g_sg = g

                if mode != modes[2]:
                    a_p = actor.forward(intact_inputs(z1, z2_c))
                    dz1_p, _ = intact_backward(actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5), z1, z2_c)
                    a_g = actor.forward(intact_inputs(z1, g_sg))
                    dz1_g, _ = intact_backward(actor.backward((2.0 / a_g.size) * (a_g - act) * 1.0), z1, g_sg)
                else:
                    # Translation-equivariant INTACT operator: A(z_anchor - z1) -> a_t!
                    # Notice: because A depends ONLY on (g - z1), any unseen compositional vector g_new
                    # lying on the parallelogram automatically produces the exact right relative displacement!
                    a_p = actor.forward(z2_c - z1)
                    dz1_p = -actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5)
                    a_g = actor.forward(g_sg - z1)
                    dz1_g = -actor.backward((2.0 / a_g.size) * (a_g - act) * 1.0)

                # Terminal attraction ||z_term - g||^2
                diff_tg = (z1 - g) * t_mask
                scale_t = 0.8 * (2.0 / max(np.sum(tm), 1.0))
                dz1_term = scale_t * diff_tg
                dg_term = -scale_t * diff_tg

                # Lyapunov contraction toward g
                d1, d2 = z1 - g_sg, z2_c - g_sg
                n1 = np.sqrt(np.sum(d1 * d1, axis=1, keepdims=True) + 1e-6)
                n2 = np.sqrt(np.sum(d2 * d2, axis=1, keepdims=True) + 1e-6)
                viol = np.maximum(0.0, n2 - 0.88 * n1) * (1.0 - t_mask)
                dz1_lyap = 0.5 * (2.0 / B) * viol * (-0.88 * d1 / n1)
                dz2_lyap = 0.5 * (2.0 / B) * viol * (d2 / n2)

                dh1 = proj_v.backward(dz1_p + dz1_g + dz1_term + dz1_lyap)
                _, dh1_s = sadl_supply_loss(h1, z1.copy(), d_loss_val=0.05)
                enc_v.backward(dh1 + 0.2 * dh1_s)

                _ = proj_v.forward(enc_v.forward(x2))
                enc_v.backward(proj_v.backward(dz2_lyap))

                if mode == modes[0]:
                    enc_l.backward(dg_term)
                    pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
                else:
                    pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()
                opt.step([gp for _, gp in pg])

            # Evaluate Seen, Zero-Shot ("Blue Square"), and Mid-Flight Steer TO Zero-Shot ("Red Circle" -> "Blue Square")
            def eval_m(eval_type):
                erng = np.random.default_rng(700 + sd)
                succ = 0
                for ep in range(36):
                    base_objs = np.array([[-0.7, -0.7], [-0.7, 0.7], [0.7, -0.7], [0.7, 0.7]])
                    objs = base_objs + erng.uniform(-0.20, 0.20, (4, 2))
                    p_e = erng.uniform(-0.9, 0.9, (2,))
                    if eval_type == "seen":
                        tid = ep % 3
                    elif eval_type == "zeroshot":
                        tid = 3
                    else:
                        tid = ep % 3  # starts on seen object, switches to UNSEEN Blue Square at t=5!
                    reached = False
                    for t in range(22):
                        if eval_type == "steer_zs" and t == 5:
                            tid = 3
                        if np.linalg.norm(p_e - objs[tid]) < 0.22:
                            if eval_type != "steer_zs" or t >= 5:
                                reached = True
                                break
                        z = proj_v.forward(enc_v.forward(render_scene(p_e, objs)))
                        g_cur = enc_l.forward(cmd_bow[tid][None]) if mode == modes[0] else llm_embs[tid][None]
                        if mode != modes[2]:
                            a = actor.forward(intact_inputs(z, g_cur))[0]
                        else:
                            a = actor.forward(g_cur - z)[0]
                        p_e = p_e + np.clip(a, -0.25, 0.25)
                    if reached:
                        succ += 1
                return 100.0 * succ / 36.0

            res[mode]["seen"].append(eval_m("seen"))
            res[mode]["zeroshot"].append(eval_m("zeroshot"))
            res[mode]["steer_zs"].append(eval_m("steer_zs"))

    return res


def main():
    t0 = time.time()
    print("=== Hard Problem 1: Action-Free Video-Native Multimodal Alignment (5 seeds) ===")
    r1 = run_hard_problem_1(seeds=5)
    for k, d in r1.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:36s} | Align Acc={np.mean(d['acc']):5.1f}% ± {np.std(d['acc']):4.1f}% | Video H var-energy={np.mean(d['vid_var']):5.1f}%")

    print("\n=== Hard Problem 2: Open Compositional Zero-Shot Language Generalization (5 seeds) ===")
    r2 = run_hard_problem_2(seeds=5)
    for k, d in r2.items():
        lbl = k.replace("\n", " ")
        print(
            f"  {lbl:38s} | Seen={np.mean(d['seen']):5.1f}% ± {np.std(d['seen']):4.1f}% | "
            f"Zero-Shot(BlueSq)={np.mean(d['zeroshot']):5.1f}% ± {np.std(d['zeroshot']):4.1f}% | "
            f"Steer->BlueSq={np.mean(d['steer_zs']):5.1f}% ± {np.std(d['steer_zs']):4.1f}%"
        )

    # Plot 2-Panel Breakthrough Figure
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "two_hard_problems_solved.png")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Panel A: Hard Problem 1 (Action-Free Video-Native Alignment)
    ax = axes[0]
    keys1 = list(r1.keys())
    x1 = np.arange(len(keys1)); w = 0.36
    m_acc = [np.mean(r1[k]["acc"]) for k in keys1]
    s_acc = [np.std(r1[k]["acc"]) for k in keys1]
    m_var = [np.mean(r1[k]["vid_var"]) for k in keys1]
    b1 = ax.bar(x1 - w/2, m_acc, w, yerr=s_acc, capsize=3, color="#386CB0", label="Video→Text Event Align Acc (%)")
    b2 = ax.bar(x1 + w/2, m_var, w, color="#E7298A", alpha=0.85, label="Video Enc H Var-Energy (%)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.2, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x1)
    ax.set_xticklabels(keys1, fontsize=8.5)
    ax.set_title("A. Hard Problem 1: Action-Free Video-Native Alignment\n(Text as Latent Action via Transition-INTACT)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Hard Problem 2 (Zero-Shot Compositional Language Generalization)
    ax = axes[1]
    keys2 = list(r2.keys())
    x2 = np.arange(len(keys2)); w2 = 0.26
    m_seen = [np.mean(r2[k]["seen"]) for k in keys2]
    s_seen = [np.std(r2[k]["seen"]) for k in keys2]
    m_zs = [np.mean(r2[k]["zeroshot"]) for k in keys2]
    s_zs = [np.std(r2[k]["zeroshot"]) for k in keys2]
    m_st = [np.mean(r2[k]["steer_zs"]) for k in keys2]
    s_st = [np.std(r2[k]["steer_zs"]) for k in keys2]
    b1 = ax.bar(x2 - w2, m_seen, w2, yerr=s_seen, capsize=3, color="#386CB0", label="Seen Instructions")
    b2 = ax.bar(x2, m_zs, w2, yerr=s_zs, capsize=3, color="#1B9E77", label="Zero-Shot (Blue Square)")
    b3 = ax.bar(x2 + w2, m_st, w2, yerr=s_st, capsize=3, color="#E7298A", label="Mid-Steer → Blue Square")
    for b in list(b1) + list(b2) + list(b3):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.2, f"{b.get_height():.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(keys2, fontsize=8.5)
    ax.set_title("B. Hard Problem 2: Zero-Shot Compositional Language\n(Frozen LLM Prior + Translation-Equivariant INTACT)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    print(f"\nSaved figure to {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
