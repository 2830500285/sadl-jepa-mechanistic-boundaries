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
# TEST A: Open Language Steering & Zero-Shot Compositional Instruction
# ==============================================================================
# 4 objects at 4 quadrants:
#   0: Red Circle   [-1, -1] attr = (color=-1, shape=-1)
#   1: Red Square   [-1, +1] attr = (color=-1, shape=+1)
#   2: Blue Circle  [+1, -1] attr = (color=+1, shape=-1)
#   3: Blue Square  [+1, +1] attr = (color=+1, shape=+1)  <-- HELD OUT IN TRAINING!
# Language instruction: compositional 4D bag-of-words [is_red, is_blue, is_circle, is_square]
# Question: Can Lyapunov-INTACT steer mid-flight AND zero-shot reach unseen "Blue Square"?

def run_test_a(seeds=5):
    res = {
        "BC (VLA-style)": {"seen": [], "steer": [], "zeroshot": []},
        "Lyapunov-INTACT (Lang->g)": {"seen": [], "steer": [], "zeroshot": []},
    }
    cmd_vecs = np.array([
        [1, 0, 1, 0],  # 0: Red Circle
        [1, 0, 0, 1],  # 1: Red Square
        [0, 1, 1, 0],  # 2: Blue Circle
        [0, 1, 0, 1],  # 3: Blue Square (UNSEEN!)
    ], dtype=np.float64)

    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        # Visual renderer: maps [p_e(2), obj0(2), obj1(2), obj2(2), obj3(2)] -> 20D obs
        W_vis = rng.normal(0.0, 0.7, (10, 20))
        bg = rng.normal(1.0, 0.2, (1, 20))

        def render_scene(p_e, objs):
            inp = np.concatenate([p_e, objs.reshape(-1)])[None, :]
            return inp @ W_vis + bg

        # Collect 60 trajectories ONLY for seen instructions {0, 1, 2}; NEVER 3 ("Blue Square")!
        o_t_l, o_n_l, cmd_l, a_l, term_l = [], [], [], [], []
        for k in range(60):
            tid = k % 3  # ONLY 0, 1, 2!
            # Objects live near their quadrants with jitter (so model learns object-attribute layout)
            base_objs = np.array([[-0.7, -0.7], [-0.7, 0.7], [0.7, -0.7], [0.7, 0.7]])
            objs = base_objs + rng.uniform(-0.22, 0.22, (4, 2))
            p_e = rng.uniform(-0.9, 0.9, (2,))
            target = objs[tid]
            for t in range(14):
                delta = target - p_e
                dist = np.linalg.norm(delta)
                a = np.clip(0.5 * delta, -0.25, 0.25)
                p_e_n = p_e + a
                o_t_l.append(render_scene(p_e, objs)[0])
                o_n_l.append(render_scene(p_e_n, objs)[0])
                cmd_l.append(cmd_vecs[tid])
                a_l.append(a)
                term_l.append(1.0 if (dist < 0.12 or t == 13) else 0.0)
                p_e = p_e_n

        o_t, o_n, cmd, a_t, term = map(np.array, (o_t_l, o_n_l, cmd_l, a_l, term_l))
        N = len(o_t)

        # 1. Train VLA-style BC: [o_t, cmd] -> a_t
        bc = MLP([Linear(24, 64, rng), ReLU(), Linear(64, 32, rng), ReLU(), Linear(32, 2, rng)])
        opt_bc = Adam([p for p, _ in bc.params_and_grads()], lr=4e-3, weight_decay=2e-4)
        for _ in range(900):
            idx = rng.choice(N, 64, replace=False)
            bc.zero_grad()
            diff = bc.forward(np.hstack([o_t[idx], cmd[idx]])) - a_t[idx]
            bc.backward((2.0 / diff.size) * diff)
            opt_bc.step([g for _, g in bc.params_and_grads()])

        # 2. Train Language-Conditioned Lyapunov-INTACT:
        #    Vision encoder E_V(o_t) -> z_t (8D)
        #    Language encoder E_L(cmd) -> g (8D) (linear compositional map into Z!)
        #    Shared operator A(z_t, z_{t+1}) -> a_t  AND  A(z_t, g) -> a_t
        #    Lyapunov attraction: ||z_term - g|| -> 0, ||z_{t+1} - g|| <= 0.88 ||z_t - g||
        z_dim = 8
        enc_v = MLP([Linear(20, 48, rng, bias_init=0.2), ReLU(), Linear(48, 24, rng, bias_init=0.1)])
        proj_v = MLP([Linear(24, z_dim, rng)])
        enc_l = MLP([Linear(4, z_dim, rng)])  # linear compositional projection into shared Z!
        actor = MLP([Linear(4 * z_dim, 48, rng), ReLU(), Linear(48, 24, rng), ReLU(), Linear(24, 2, rng)])

        all_pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
        opt_i = Adam([p for p, _ in all_pg], lr=4e-3, weight_decay=2e-4)

        for _ in range(1000):
            idx = rng.choice(N, 64, replace=False)
            enc_v.zero_grad(); proj_v.zero_grad(); enc_l.zero_grad(); actor.zero_grad()
            x1, x2, cm, act, tm = o_t[idx], o_n[idx], cmd[idx], a_t[idx], term[idx]
            B = len(x1)

            z2 = proj_v.forward(enc_v.forward(x2))
            z2_c = z2.copy()
            h1 = enc_v.forward(x1)
            z1 = proj_v.forward(h1)
            g = enc_l.forward(cm)
            g_sg = g.copy()

            # Call 1: single-step physical transition
            a_p = actor.forward(intact_inputs(z1, z2_c))
            dz1_p, _ = intact_backward(actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5), z1, z2_c)

            # Call 2: language goal intent
            a_g = actor.forward(intact_inputs(z1, g_sg))
            dz1_g, _ = intact_backward(actor.backward((2.0 / a_g.size) * (a_g - act) * 1.0), z1, g_sg)

            # Terminal attraction: ||z_term - g||^2 (updates both z1 and g!)
            t_mask = tm[:, None]
            diff_tg = (z1 - g) * t_mask
            scale_t = 0.6 * (2.0 / max(np.sum(tm), 1.0))
            dz1_term = scale_t * diff_tg
            dg_term = -scale_t * diff_tg

            # Lyapunov contraction toward language attractor g: ||z2 - g|| <= 0.88 ||z1 - g||
            d1 = z1 - g_sg
            d2 = z2_c - g_sg
            n1 = np.sqrt(np.sum(d1 * d1, axis=1, keepdims=True) + 1e-6)
            n2 = np.sqrt(np.sum(d2 * d2, axis=1, keepdims=True) + 1e-6)
            viol = np.maximum(0.0, n2 - 0.88 * n1) * (1.0 - t_mask)
            dz1_lyap = 0.5 * (2.0 / B) * viol * (-0.88 * d1 / n1)
            dz2_lyap = 0.5 * (2.0 / B) * viol * (d2 / n2)

            # Mild variance floor on Z
            zc = z1 - np.mean(z1, axis=0, keepdims=True)
            dz1_var = (-0.2 * (2.0 / B) * zc) if np.mean(np.sum(zc * zc, axis=1)) < 1.2 else 0.0

            dz1_tot = dz1_p + dz1_g + dz1_term + dz1_lyap + dz1_var
            dh1 = proj_v.backward(dz1_tot)
            _, dh1_sadl = sadl_supply_loss(h1, z1.copy(), d_loss_val=0.05)
            enc_v.backward(dh1 + 0.25 * dh1_sadl)

            _ = proj_v.forward(enc_v.forward(x2))
            enc_v.backward(proj_v.backward(dz2_lyap))

            enc_l.backward(dg_term)
            all_pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
            opt_i.step([g_p for _, g_p in all_pg])

        # Evaluate 3 protocols: Seen, Mid-Rollout Steering, Unseen Compositional Zero-Shot ("Blue Square")
        def eval_lang(pol_fn, mode):
            erng = np.random.default_rng(700 + sd)
            succ = 0
            n_ep = 36
            for ep in range(n_ep):
                base_objs = np.array([[-0.7, -0.7], [-0.7, 0.7], [0.7, -0.7], [0.7, 0.7]])
                objs = base_objs + erng.uniform(-0.22, 0.22, (4, 2))
                p_e = erng.uniform(-0.9, 0.9, (2,))
                if mode == "seen":
                    tid = ep % 3
                elif mode == "steer":
                    tid = ep % 3
                    new_tid = (tid + 1) % 3
                else:
                    tid = 3  # UNSEEN "Blue Square"!
                reached = False
                for t in range(22):
                    if mode == "steer" and t == 5:
                        tid = new_tid  # Switch language instruction mid-flight!
                    if np.linalg.norm(p_e - objs[tid]) < 0.22:
                        if mode != "steer" or t >= 5:
                            reached = True
                            break
                    obs = render_scene(p_e, objs)
                    a = np.clip(pol_fn(obs, cmd_vecs[tid][None, :])[0], -0.25, 0.25)
                    p_e = p_e + a
                if reached:
                    succ += 1
            return 100.0 * succ / n_ep

        bc_pol = lambda o, c: bc.forward(np.hstack([o, c]))
        int_pol = lambda o, c: actor.forward(intact_inputs(proj_v.forward(enc_v.forward(o)), enc_l.forward(c)))

        for m in ("seen", "steer", "zeroshot"):
            res["BC (VLA-style)"][m].append(eval_lang(bc_pol, m))
            res["Lyapunov-INTACT (Lang->g)"][m].append(eval_lang(int_pol, m))

    return res


# ==============================================================================
# TEST B: Contact-Rich / Occluded Peg-in-Hole (Vision-Only vs Vision+Force+SADL)
# ==============================================================================
# 2D Peg-in-Hole: peg (x, y) must align x -> x_hole (tolerance 0.06) while inserting y: 1.0 -> 0.0.
# - When y < 0.45 (approaching/entering slot): Vision is OCCLUDED (x noise spikes 12x!).
# - Force/Tactile sensor is ZERO for y >= 0.45 (sparse in 60% of frames!), and gives sharp
#   lateral contact force f_x = k*(x_hole - x) when y < 0.45!
# Question: (1) Does pure visual compression hit an info wall? (2) Does naive multimodal fusion
#           collapse the sparse Force encoder? (3) Does per-modality SADL fix Force fusion?

def run_test_b(seeds=5):
    modes = ["Vision-Only", "Vis+Force (No SADL)", "Vis+Force (+SADL 2.0)"]
    res = {m: {"succ": [], "force_var": []} for m in modes}

    for sd in range(seeds):
        rng = np.random.default_rng(200 + sd)
        W_v = rng.normal(0.0, 0.8, (3, 16))
        W_f = rng.normal(0.0, 0.8, (2, 12))
        bg_v = rng.normal(2.0, 0.3, (1, 16))
        bg_f = rng.normal(2.5, 0.3, (1, 12))  # strong constant bias on sparse force sensor!

        def obs_vis_force(x, y, x_hole, r):
            # Vision gets heavily occluded near contact (y < 0.45)!
            vis_noise = 0.35 if y < 0.45 else 0.02
            v_in = np.array([[x + r.normal(0, vis_noise), y, x_hole + r.normal(0, vis_noise)]])
            o_v = v_in @ W_v + bg_v
            # Force is ZERO in free space, sharp directional contact cue when y < 0.45!
            if y < 0.45:
                fx = np.clip(4.0 * (x_hole - x), -1.5, 1.5)
                fy = 1.0 if abs(x - x_hole) > 0.08 else 0.2
            else:
                fx, fy = 0.0, 0.0
            o_f = np.array([[fx, fy]]) @ W_f + bg_f
            return o_v[0], o_f[0]

        # Collect 50 expert insertion trajectories
        ov_l, of_l, ovn_l, ofn_l, a_l, term_l = [], [], [], [], [], []
        for k in range(50):
            x_hole = rng.uniform(-0.6, 0.6)
            x = rng.uniform(-0.8, 0.8)
            y = 1.0
            for t in range(18):
                dx = np.clip(0.65 * (x_hole - x), -0.18, 0.18)
                # Only push down fast when aligned, otherwise align first
                dy = -0.12 if (y > 0.45 or abs(x - x_hole) < 0.09) else -0.02
                a = np.array([dx, dy])
                xn, yn = x + dx, max(0.0, y + dy)
                ov, of = obs_vis_force(x, y, x_hole, rng)
                ovn, ofn = obs_vis_force(xn, yn, x_hole, rng)
                ov_l.append(ov); of_l.append(of); ovn_l.append(ovn); ofn_l.append(ofn)
                a_l.append(a); term_l.append(1.0 if (yn < 0.08 and abs(x - x_hole) < 0.08) else 0.0)
                x, y = xn, yn

        ov, of, ovn, ofn, a_t, term = map(np.array, (ov_l, of_l, ovn_l, ofn_l, a_l, term_l))
        N = len(ov)
        z_dim = 8

        for mode in modes:
            mrng = np.random.default_rng(300 + sd)
            enc_v = MLP([Linear(16, 32, mrng, bias_init=0.3), ReLU(), Linear(32, 16, mrng, bias_init=2.0, scale=0.25)])
            proj_v = MLP([Linear(16, z_dim, mrng), BatchNorm1d(z_dim)])
            enc_f = MLP([Linear(12, 24, mrng, bias_init=0.3), ReLU(), Linear(24, 16, mrng, bias_init=2.5, scale=0.15)])
            proj_f = MLP([Linear(16, z_dim, mrng), BatchNorm1d(z_dim)])
            actor = MLP([Linear(4 * z_dim, 32, mrng), ReLU(), Linear(32, 2, mrng)])

            use_force = (mode != "Vision-Only")
            use_sadl = (mode == "Vis+Force (+SADL 2.0)")

            def get_pg():
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()
                if use_force:
                    pg += enc_f.params_and_grads() + proj_f.params_and_grads()
                return pg

            opt = Adam([p for p, _ in get_pg()], lr=8e-3, weight_decay=5e-3)

            for _ in range(700):
                idx = mrng.choice(N, 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); enc_f.zero_grad(); proj_f.zero_grad(); actor.zero_grad()

                # Forward target next state
                zv2 = proj_v.forward(enc_v.forward(ovn[idx])).copy()
                z2_c = zv2 + (proj_f.forward(enc_f.forward(ofn[idx])).copy() if use_force else 0.0)

                # Forward current state
                hv1 = enc_v.forward(ov[idx]); zv1 = proj_v.forward(hv1)
                if use_force:
                    hf1 = enc_f.forward(of[idx]); zf1 = proj_f.forward(hf1)
                    z1 = zv1 + zf1
                else:
                    z1 = zv1

                g0 = np.zeros_like(z1)
                a_p = actor.forward(intact_inputs(z1, z2_c))
                dz1_p, _ = intact_backward(actor.backward((2.0 / a_p.size) * (a_p - a_t[idx]) * 0.5), z1, z2_c)
                a_g = actor.forward(intact_inputs(z1, g0))
                dz1_g, _ = intact_backward(actor.backward((2.0 / a_g.size) * (a_g - a_t[idx]) * 1.0), z1, g0)
                dz1 = dz1_p + dz1_g

                dhv = proj_v.backward(dz1)
                if use_sadl:
                    _, dhv_s = sadl_supply_loss(hv1, zv1.copy(), d_loss_val=0.05)
                    enc_v.backward(dhv + 0.4 * dhv_s)
                else:
                    enc_v.backward(dhv)

                if use_force:
                    dhf = proj_f.backward(dz1)
                    if use_sadl:
                        _, dhf_s = sadl_supply_loss(hf1, zf1.copy(), d_loss_val=0.05)
                        enc_f.backward(dhf + 0.5 * dhf_s)
                    else:
                        enc_f.backward(dhf)

                opt.step([g for _, g in get_pg()])

            enc_v.set_train(False); proj_v.set_train(False)
            enc_f.set_train(False); proj_f.set_train(False)

            # Evaluate peg-in-hole insertion success (must reach y < 0.08 with |x - x_hole| < 0.08 without jamming!)
            erng = np.random.default_rng(800 + sd)
            succ = 0
            for _ in range(50):
                x_hole = erng.uniform(-0.6, 0.6)
                x = erng.uniform(-0.8, 0.8)
                y = 1.0
                inserted = False
                for t in range(25):
                    o_v_cur, o_f_cur = obs_vis_force(x, y, x_hole, erng)
                    zv = proj_v.forward(enc_v.forward(o_v_cur[None, :]))
                    z = zv + (proj_f.forward(enc_f.forward(o_f_cur[None, :])) if use_force else 0.0)
                    a = actor.forward(intact_inputs(z, np.zeros_like(z)))[0]
                    dx = float(np.clip(a[0], -0.18, 0.18))
                    dy = float(np.clip(a[1], -0.15, 0.02))
                    x += dx
                    # Physical contact constraint: cannot penetrate below y=0.30 unless aligned |x - x_hole| < 0.08!
                    if y + dy < 0.30 and abs(x - x_hole) > 0.08:
                        y = max(y, 0.30)  # jammed on rim!
                    else:
                        y = max(0.0, y + dy)
                    if y < 0.08 and abs(x - x_hole) < 0.08:
                        inserted = True
                        break
                if inserted:
                    succ += 1
            res[mode]["succ"].append(100.0 * succ / 50.0)
            res[mode]["force_var"].append(var_energy_ratio(enc_f.forward(of)) * 100.0 if use_force else 0.0)

    return res


# ==============================================================================
# TEST C: Decoder-Free Video-Native Multimodal Alignment (Asymmetric Video+Text)
# ==============================================================================
# 8 semantic event classes (e.g., 8 physical actions).
# - Video modality: 48D high-dim noisy temporal sequence + strong shared background bias.
# - Text modality:  8D clean discrete one-hot / dense embedding.
# Jointly project Video & Text into a single decoder-free space Z via bidirectional prediction.
# Compare: Naive (Demand-only) vs SADL 1.0 (Rigid Gaussian) vs SADL 2.0 (Natural Geometry + Supply Guard).
# Measure: Cross-modal Text->Video Top-1 Retrieval Acc (%) & Video Encoder hidden collapse!

def run_test_c(seeds=5):
    modes = ["Demand-only (Naive)", "SADL 1.0 (Gaussian)", "SADL 2.0 (Natural)"]
    res = {m: {"ret_acc": [], "vid_var": []} for m in modes}

    for sd in range(seeds):
        rng = np.random.default_rng(400 + sd)
        n_cls = 8
        n_tr, n_te = 480, 160
        W_vid_proto = rng.normal(0.0, 0.9, (n_cls, 48))
        bg_vid = rng.normal(3.0, 0.4, (1, 48))

        def sample_pairs(n, r):
            y = r.integers(0, n_cls, size=n)
            txt = np.eye(n_cls)[y]
            vid = W_vid_proto[y] + r.normal(0.0, 1.3, (n, 48)) + bg_vid  # noisy high-dim video + huge bias!
            return vid, txt, y

        v_tr, t_tr, y_tr = sample_pairs(n_tr, rng)
        v_te, t_te, y_te = sample_pairs(n_te, rng)
        z_dim = 8

        for mode in modes:
            mrng = np.random.default_rng(500 + sd)
            use_bn = (mode != "SADL 2.0 (Natural)")
            enc_v = MLP([Linear(48, 36, mrng, bias_init=0.4), ReLU(), Linear(36, 16, mrng, bias_init=3.0, scale=0.15)])
            proj_v = MLP([Linear(16, z_dim, mrng)] + ([BatchNorm1d(z_dim)] if use_bn else []))
            enc_t = MLP([Linear(n_cls, 16, mrng), ReLU(), Linear(16, z_dim, mrng)])

            pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_t.params_and_grads()
            opt = Adam([p for p, _ in pg], lr=1.5e-2, weight_decay=8e-3)

            for _ in range(450):
                idx = mrng.choice(n_tr, 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); enc_t.zero_grad()
                hv = enc_v.forward(v_tr[idx])
                zv = proj_v.forward(hv)
                zt = enc_t.forward(t_tr[idx])

                # Bidirectional alignment: MSE(zv, sg(zt)) + MSE(zt, sg(zv))
                diff_v = zv - zt.copy()
                diff_t = zt - zv.copy()
                dzv = (2.0 / diff_v.size) * diff_v
                dzt = (2.0 / diff_t.size) * diff_t

                if mode in ("Demand-only (Naive)", "SADL 1.0 (Gaussian)"):
                    dv_loss, dzv_d = vicreg_loss(zv)
                    _, dzt_d = vicreg_loss(zt)
                    dzv += 0.5 * dzv_d
                    dzt += 0.5 * dzt_d
                    dhv = proj_v.backward(dzv)
                    if mode == "SADL 1.0 (Gaussian)":
                        _, dhv_s = sadl_supply_loss(hv, zv.copy(), dv_loss)
                        enc_v.backward(dhv + 0.5 * dhv_s)
                    else:
                        enc_v.backward(dhv)
                else:
                    # SADL 2.0 (Natural): contrast/repulsion on class centroids + SADL supply guard, NO Gaussian prior!
                    # Mild uniform dispersion (only push apart mismatched text prototypes in Z)
                    _, dzt_d = vicreg_loss(zt, var_w=0.6, cov_w=0.05)  # lightweight non-collapse on text anchors
                    dzt += 0.4 * dzt_d
                    dhv = proj_v.backward(dzv)
                    _, dhv_s = sadl_supply_loss(hv, zv.copy(), d_loss_val=0.05)
                    enc_v.backward(dhv + 0.5 * dhv_s)

                enc_t.backward(dzt)
                opt.step([g for _, g in enc_v.params_and_grads() + proj_v.params_and_grads() + enc_t.params_and_grads()])

            enc_v.set_train(False); proj_v.set_train(False)
            # Zero-shot Text->Video classification via nearest text prototype in shared Z
            hv_te = enc_v.forward(v_te)
            zv_te = proj_v.forward(hv_te)
            zt_proto = enc_t.forward(np.eye(n_cls))
            # Cosine / L2 nearest prototype
            dists = np.sum((zv_te[:, None, :] - zt_proto[None, :, :]) ** 2, axis=2)
            preds = np.argmin(dists, axis=1)
            acc = 100.0 * np.mean(preds == y_te)
            res[mode]["ret_acc"].append(acc)
            res[mode]["vid_var"].append(var_energy_ratio(hv_te) * 100.0)

    return res


def main():
    t0 = time.time()
    print("=== Test A: Open Language Steering & Zero-Shot Compositional Instruction (5 seeds) ===")
    res_a = run_test_a(seeds=5)
    for k, d in res_a.items():
        print(
            f"  {k:28s} | Seen={np.mean(d['seen']):5.1f}% ± {np.std(d['seen']):4.1f}% | "
            f"Mid-Steer={np.mean(d['steer']):5.1f}% ± {np.std(d['steer']):4.1f}% | "
            f"Zero-Shot(BlueSq)={np.mean(d['zeroshot']):5.1f}% ± {np.std(d['zeroshot']):4.1f}%"
        )

    print("\n=== Test B: Contact-Rich Occluded Peg-in-Hole (5 seeds) ===")
    res_b = run_test_b(seeds=5)
    for k, d in res_b.items():
        print(
            f"  {k:24s} | Insertion Success={np.mean(d['succ']):5.1f}% ± {np.std(d['succ']):4.1f}% | "
            f"Force Enc H var-energy={np.mean(d['force_var']):5.1f}%"
        )

    print("\n=== Test C: Decoder-Free Video-Native Multimodal Alignment (5 seeds) ===")
    res_c = run_test_c(seeds=5)
    for k, d in res_c.items():
        print(
            f"  {k:24s} | Video->Text Align Acc={np.mean(d['ret_acc']):5.1f}% ± {np.std(d['ret_acc']):4.1f}% | "
            f"Video Enc H var-energy={np.mean(d['vid_var']):5.1f}%"
        )

    # Plot 3-Panel Frontier Stress-Test Figure
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "frontier_jepa_stress_test.png")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Panel A: Language Steering & Zero-Shot Compositional
    ax = axes[0]
    x = np.arange(3); w = 0.35
    bc_m = [np.mean(res_a["BC (VLA-style)"][k]) for k in ("seen", "steer", "zeroshot")]
    bc_s = [np.std(res_a["BC (VLA-style)"][k]) for k in ("seen", "steer", "zeroshot")]
    in_m = [np.mean(res_a["Lyapunov-INTACT (Lang->g)"][k]) for k in ("seen", "steer", "zeroshot")]
    in_s = [np.std(res_a["Lyapunov-INTACT (Lang->g)"][k]) for k in ("seen", "steer", "zeroshot")]
    b1 = ax.bar(x - w/2, bc_m, w, yerr=bc_s, capsize=3, color="#D95F02", label="BC (VLA-style)")
    b2 = ax.bar(x + w/2, in_m, w, yerr=in_s, capsize=3, color="#1B9E77", label="Lyapunov-INTACT (Lang→g)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Seen\nInstruction", "Mid-Flight\nSteering", "Zero-Shot\n(Blue Square)"], fontsize=9)
    ax.set_title("A. Language Steering & Zero-Shot", fontsize=11, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Occluded Contact-Rich Peg-in-Hole
    ax = axes[1]
    labels_b = ["Vision-Only\n(Occluded)", "Vis+Force\n(No SADL)", "Vis+Force\n(+SADL 2.0)"]
    keys_b = ["Vision-Only", "Vis+Force (No SADL)", "Vis+Force (+SADL 2.0)"]
    m_b = [np.mean(res_b[k]["succ"]) for k in keys_b]
    s_b = [np.std(res_b[k]["succ"]) for k in keys_b]
    bars_b = ax.bar(labels_b, m_b, yerr=s_b, capsize=4, color=["#999999", "#D95F02", "#1B9E77"], width=0.55)
    for b, k in zip(bars_b, keys_b):
        extra = f"\n(F-var {np.mean(res_b[k]['force_var']):.0f}%)" if k != "Vision-Only" else ""
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%{extra}", ha="center", fontsize=8.5)
    ax.set_title("B. Contact-Rich Occluded Peg-in-Hole", fontsize=11, fontweight="bold")
    ax.set_ylabel("Insertion Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Decoder-Free Video-Native Multimodal Alignment
    ax = axes[2]
    keys_c = ["Demand-only (Naive)", "SADL 1.0 (Gaussian)", "SADL 2.0 (Natural)"]
    x_c = np.arange(3)
    m_acc = [np.mean(res_c[k]["ret_acc"]) for k in keys_c]
    s_acc = [np.std(res_c[k]["ret_acc"]) for k in keys_c]
    m_var = [np.mean(res_c[k]["vid_var"]) for k in keys_c]
    b1 = ax.bar(x_c - w/2, m_acc, w, yerr=s_acc, capsize=3, color="#386CB0", label="Video→Text Align Acc (%)")
    b2 = ax.bar(x_c + w/2, m_var, w, color="#E7298A", alpha=0.85, label="Video Enc H Var-Energy (%)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x_c)
    ax.set_xticklabels(["Demand-only\n(Naive)", "SADL 1.0\n(Gaussian)", "SADL 2.0\n(Natural)"], fontsize=9)
    ax.set_title("C. Decoder-Free Video+Text Alignment", fontsize=11, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    print(f"\nSaved figure to {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
