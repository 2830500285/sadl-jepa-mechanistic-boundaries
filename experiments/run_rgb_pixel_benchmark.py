import os
import time
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Pure-NumPy Differentiable Modules (including Spatial-Softmax RGB Encoder)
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


class Conv1x1SpatialSoftmax:
    """
    Standard robotic vision bottleneck (Finn et al. / Diffusion Policy / INTACT style):
      Input:  (B, H*W, 3) RGB pixels
      1. Learnable 1x1 Conv (color/appearance filter bank): (B, H*W, 3) -> (B, H*W, K)
      2. Spatial Softmax over H*W grid -> expected (x, y) keypoints for each of K channels -> (B, 2*K)
    Fast, vectorized, 100% differentiable in pure NumPy!
    """
    def __init__(self, n_kp, coords_hw, rng, temp=0.35):
        self.n_kp = n_kp
        self.coords = coords_hw  # (HW, 2)
        self.temp = temp
        self.W = rng.normal(0.0, 1.0, (3, n_kp)).astype(np.float64)
        self.b = np.zeros((n_kp,), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None

    def forward(self, img_flat_hw3):
        # img_flat_hw3: (B, HW, 3)
        logits = (img_flat_hw3 @ self.W + self.b) / self.temp  # (B, HW, K)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)  # (B, HW, K)
        # Expected (x, y): einsum('bhk,hd->bkd', probs, coords) -> (B, K, 2) -> (B, 2K)
        kp = np.einsum("bhk,hd->bkd", probs, self.coords)
        self.cache = (img_flat_hw3, probs, kp)
        return kp.reshape(img_flat_hw3.shape[0], -1)

    def backward(self, dkp_flat):
        img, probs, kp = self.cache
        B = img.shape[0]
        dkp = dkp_flat.reshape(B, self.n_kp, 2)  # (B, K, 2)
        # dL/dprobs[b,h,k] = sum_d dkp[b,k,d] * coords[h,d]
        dprobs = np.einsum("bkd,hd->bhk", dkp, self.coords)  # (B, HW, K)
        # Softmax backward: dlogits = probs * (dprobs - sum_h probs * dprobs) / temp
        dot = np.sum(probs * dprobs, axis=1, keepdims=True)
        dlogits = probs * (dprobs - dot) / self.temp  # (B, HW, K)
        self.dW += np.einsum("bhc,bhk->ck", img, dlogits)
        self.db += np.sum(dlogits, axis=(0, 1))
        return None  # input pixels don't need grad

    def zero_grad(self):
        self.dW.fill(0.0)
        self.db.fill(0.0)

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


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
            if dy is None:
                break
        return dy

    def zero_grad(self):
        for l in self.layers:
            l.zero_grad()

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.extend(l.params_and_grads())
        return out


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
# 2. Vectorized 16x16x3 RGB Renderers
# ==============================================================================

GRID_Y, GRID_X = np.mgrid[0:16, 0:16]
GX = (GRID_X / 15.0) * 2.0 - 1.0
GY = (GRID_Y / 15.0) * 2.0 - 1.0
COORDS_HW = np.stack([GX.reshape(-1), GY.reshape(-1)], axis=1)  # (256, 2)


def render_peg_rgb(x, y, x_hole, rng):
    img = np.full((16, 16, 3), 0.85, dtype=np.float64)
    base_mask = (GY > 0.35)
    img[base_mask] = [0.35, 0.35, 0.40]
    hole_mask = base_mask & (np.abs(GX - x_hole) < 0.16)
    img[hole_mask] = [0.15, 0.80, 0.25]
    peg_tip_y = 0.65 - 1.3 * y
    peg_mask = (np.abs(GX - x) < 0.12) & (GY <= peg_tip_y) & (GY >= peg_tip_y - 0.55)
    img[peg_mask] = [0.15, 0.35, 0.95]
    if y < 0.45:
        occ_mask = (np.abs(GX - x) < 0.55) & (GY >= peg_tip_y - 0.35) & (GY <= 0.85)
        img[occ_mask] = [0.10, 0.10, 0.10]
    return np.clip(img + rng.normal(0.0, 0.015, img.shape), 0.0, 1.0)


def render_multiobj_rgb(p_e, objs, domain="sim", rng=None):
    if domain == "real":
        theta = np.deg2rad(25.0)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        p_e = p_e @ R
        objs = objs @ R

    bg_col = [0.92, 0.92, 0.90] if domain == "sim" else [0.18, 0.22, 0.28]
    img = np.tile(np.array(bg_col, dtype=np.float64), (16, 16, 1))

    # 4 visually distinct compositional objects
    colors = [[0.92, 0.15, 0.15], [0.95, 0.45, 0.10], [0.15, 0.30, 0.95], [0.10, 0.70, 0.95]]
    is_circle = [True, False, True, False]
    for i in range(4):
        ox, oy = objs[i]
        mask = (((GX - ox) ** 2 + (GY - oy) ** 2) < (0.20 ** 2)) if is_circle[i] else ((np.abs(GX - ox) < 0.19) & (np.abs(GY - oy) < 0.19))
        img[mask] = np.array(colors[i]) * (1.0 if domain == "sim" else 0.82)

    ee_mask = ((GX - p_e[0]) ** 2 + (GY - p_e[1]) ** 2) < (0.15 ** 2)
    img[ee_mask] = [0.15, 0.88, 0.25] if domain == "sim" else [0.95, 0.88, 0.15]
    if rng is not None:
        img = np.clip(img + rng.normal(0.0, 0.012, img.shape), 0.0, 1.0)
    return img


# ==============================================================================
# LINE 1 (Real RGB Pixels + Spatial Softmax): Occluded Peg-in-Hole + Sparse Force
# ==============================================================================

def run_rgb_line1(seeds=3):
    modes = ["RGB-Only\n(Occluded)", "RGB+Force\n(No SADL)", "RGB+Force\n(+Per-Mod SADL)"]
    res = {m: {"succ": [], "force_var": []} for m in modes}
    sample_imgs = {}

    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        W_f = rng.normal(0.0, 0.8, (2, 12))
        bg_f = rng.normal(2.5, 0.3, (1, 12))

        def get_force(x, y, x_hole):
            if y < 0.45:
                fx = np.clip(4.0 * (x_hole - x), -1.5, 1.5)
                fy = 1.0 if abs(x - x_hole) > 0.08 else 0.2
            else:
                fx, fy = 0.0, 0.0
            return (np.array([[fx, fy]]) @ W_f + bg_f)[0]

        ov_l, of_l, ovn_l, ofn_l, a_l = [], [], [], [], []
        for k in range(45):
            x_hole = rng.uniform(-0.55, 0.55)
            x = rng.uniform(-0.75, 0.75)
            y = 1.0
            for t in range(16):
                dx = np.clip(0.65 * (x_hole - x), -0.18, 0.18)
                dy = -0.13 if (y > 0.45 or abs(x - x_hole) < 0.09) else -0.02
                xn, yn = x + dx, max(0.0, y + dy)
                im1 = render_peg_rgb(x, y, x_hole, rng)
                im2 = render_peg_rgb(xn, yn, x_hole, rng)
                if sd == 0 and k == 0 and t == 0:
                    sample_imgs["peg_clear"] = im1
                if sd == 0 and k == 0 and y < 0.45 and "peg_occ" not in sample_imgs:
                    sample_imgs["peg_occ"] = im1
                ov_l.append(im1.reshape(256, 3)); ovn_l.append(im2.reshape(256, 3))
                of_l.append(get_force(x, y, x_hole)); ofn_l.append(get_force(xn, yn, x_hole))
                a_l.append([dx, dy])
                x, y = xn, yn

        ov, of, ovn, ofn, a_t = map(np.array, (ov_l, of_l, ovn_l, ofn_l, a_l))
        N = len(ov)
        z_dim = 8

        for mode in modes:
            mrng = np.random.default_rng(200 + sd)
            enc_v = MLP([
                Conv1x1SpatialSoftmax(6, COORDS_HW, mrng),
                Linear(12, 24, mrng, bias_init=0.2), ReLU(),
                Linear(24, 16, mrng, bias_init=1.5, scale=0.3),
            ])
            proj_v = MLP([Linear(16, z_dim, mrng), BatchNorm1d(z_dim)])
            enc_f = MLP([Linear(12, 24, mrng, bias_init=0.3), ReLU(), Linear(24, 16, mrng, bias_init=2.5, scale=0.15)])
            proj_f = MLP([Linear(16, z_dim, mrng), BatchNorm1d(z_dim)])
            actor = MLP([Linear(4 * z_dim, 32, mrng), ReLU(), Linear(32, 2, mrng)])

            use_force = (mode != modes[0])
            use_sadl = (mode == modes[2])

            def get_pg():
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()
                if use_force:
                    pg += enc_f.params_and_grads() + proj_f.params_and_grads()
                return pg

            opt = Adam([p for p, _ in get_pg()], lr=8e-3, weight_decay=3e-3)

            for _ in range(450):
                idx = mrng.choice(N, 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); enc_f.zero_grad(); proj_f.zero_grad(); actor.zero_grad()

                zv2 = proj_v.forward(enc_v.forward(ovn[idx])).copy()
                z2_c = zv2 + (proj_f.forward(enc_f.forward(ofn[idx])).copy() if use_force else 0.0)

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
                    enc_v.backward(dhv + 0.35 * dhv_s)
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

            erng = np.random.default_rng(700 + sd)
            succ = 0
            for _ in range(40):
                x_hole = erng.uniform(-0.55, 0.55)
                x = erng.uniform(-0.75, 0.75)
                y = 1.0
                inserted = False
                for t in range(24):
                    img = render_peg_rgb(x, y, x_hole, erng).reshape(1, 256, 3)
                    zv = proj_v.forward(enc_v.forward(img))
                    z = zv + (proj_f.forward(enc_f.forward(get_force(x, y, x_hole)[None])) if use_force else 0.0)
                    a = actor.forward(intact_inputs(z, np.zeros_like(z)))[0]
                    dx = float(np.clip(a[0], -0.18, 0.18))
                    dy = float(np.clip(a[1], -0.15, 0.02))
                    x += dx
                    if y + dy < 0.30 and abs(x - x_hole) > 0.08:
                        y = max(y, 0.30)
                    else:
                        y = max(0.0, y + dy)
                    if y < 0.08 and abs(x - x_hole) < 0.08:
                        inserted = True
                        break
                if inserted:
                    succ += 1
            res[mode]["succ"].append(100.0 * succ / 40.0)
            res[mode]["force_var"].append(var_energy_ratio(enc_f.forward(of)) * 100.0 if use_force else 0.0)

    return res, sample_imgs


# ==============================================================================
# LINE 2 (Real RGB Pixels + Spatial Softmax): Zero-Shot Language + Sim2Real Calib
# ==============================================================================

def run_rgb_line2(seeds=3):
    res_lang = {"No Prior\n(From Scratch)": {"seen": [], "zs": []},
                "Frozen LLM +\nEquiv-INTACT": {"seen": [], "zs": []}}
    res_s2r = {"Zero-Shot\n(No FT)": [], "Freeze Up\nFT Down (VLA)": [], "Freeze Down\nCalib Up (Inv)": []}
    sample_imgs = {}

    attrs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    cmd_bow = np.array([[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 1]], dtype=np.float64)

    for sd in range(seeds):
        rng = np.random.default_rng(300 + sd)
        z_dim = 8
        Q_llm, _ = np.linalg.qr(rng.normal(0.0, 1.0, (z_dim, 2)))
        llm_embs = (attrs @ Q_llm.T) * 1.2

        def collect_rgb(n_trajs, domain, allowed_tids, r):
            o1_l, o2_l, ti_l, a_l, tm_l = [], [], [], [], []
            for k in range(n_trajs):
                tid = allowed_tids[k % len(allowed_tids)]
                base_objs = np.array([[-0.65, -0.65], [-0.65, 0.65], [0.65, -0.65], [0.65, 0.65]])
                objs = base_objs + r.uniform(-0.14, 0.14, (4, 2))
                p_e = r.uniform(-0.85, 0.85, (2,))
                for t in range(14):
                    delta = objs[tid] - p_e
                    dist = np.linalg.norm(delta)
                    a = np.clip(0.5 * delta, -0.25, 0.25)
                    p_en = p_e + a
                    im1 = render_multiobj_rgb(p_e, objs, domain=domain, rng=r)
                    im2 = render_multiobj_rgb(p_en, objs, domain=domain, rng=r)
                    if sd == 0 and k == 0 and t == 0:
                        sample_imgs[f"multi_{domain}"] = im1
                    o1_l.append(im1.reshape(256, 3)); o2_l.append(im2.reshape(256, 3))
                    ti_l.append(tid); a_l.append(a)
                    tm_l.append(1.0 if (dist < 0.14 or t == 13) else 0.0)
                    p_e = p_en
            return map(np.array, (o1_l, o2_l, ti_l, a_l, tm_l))

        o1, o2, tids, a_t, term = collect_rgb(54, "sim", [0, 1, 2], rng)
        N = len(o1)
        trained_equiv = None

        for mname in list(res_lang.keys()):
            mrng = np.random.default_rng(400 + sd)
            is_equiv = ("Equiv" in mname)
            if not is_equiv:
                enc_v = MLP([
                    Conv1x1SpatialSoftmax(8, COORDS_HW, mrng),
                    Linear(16, 32, mrng, bias_init=0.1), ReLU(),
                    Linear(32, 20, mrng, bias_init=0.1),
                ])
                proj_v = MLP([Linear(20, z_dim, mrng)])
                enc_l = MLP([Linear(4, z_dim, mrng)])
                actor = MLP([Linear(4 * z_dim, 32, mrng), ReLU(), Linear(32, 2, mrng)])
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
            else:
                # Spatial-Softmax RGB Encoder -> Smooth Equivariant Projection -> Translation-Equivariant Actor A(g - z_t)
                enc_v = MLP([
                    Conv1x1SpatialSoftmax(8, COORDS_HW, mrng),
                    Linear(16, 20, mrng, bias_init=0.0),
                ])
                proj_v = MLP([Linear(20, z_dim, mrng, bias_init=0.0)])
                enc_l = None
                actor = MLP([Linear(z_dim, 32, mrng), ReLU(), Linear(32, 2, mrng)])
                pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()

            opt = Adam([p for p, _ in pg], lr=6e-3, weight_decay=2e-4)
            for _ in range(600):
                idx = mrng.choice(N, 64, replace=False)
                enc_v.zero_grad(); proj_v.zero_grad(); actor.zero_grad()
                if enc_l: enc_l.zero_grad()

                x1, x2, ti, act, tm = o1[idx], o2[idx], tids[idx], a_t[idx], term[idx]
                B = len(x1); t_mask = tm[:, None]
                z2_c = proj_v.forward(enc_v.forward(x2)).copy()
                h1 = enc_v.forward(x1); z1 = proj_v.forward(h1)
                g = enc_l.forward(cmd_bow[ti]) if enc_l else llm_embs[ti]
                g_sg = g.copy()

                if not is_equiv:
                    a_p = actor.forward(intact_inputs(z1, z2_c))
                    dz1_p, _ = intact_backward(actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5), z1, z2_c)
                    a_g = actor.forward(intact_inputs(z1, g_sg))
                    dz1_g, _ = intact_backward(actor.backward((2.0 / a_g.size) * (a_g - act) * 1.0), z1, g_sg)
                else:
                    a_p = actor.forward(z2_c - z1)
                    dz1_p = -actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5)
                    a_g = actor.forward(g_sg - z1)
                    dz1_g = -actor.backward((2.0 / a_g.size) * (a_g - act) * 1.0)

                diff_tg = (z1 - g) * t_mask
                sc = 0.8 * (2.0 / max(np.sum(tm), 1.0))
                dz1_term = sc * diff_tg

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

                if enc_l:
                    enc_l.backward(-sc * diff_tg)
                    pg = enc_v.params_and_grads() + proj_v.params_and_grads() + enc_l.params_and_grads() + actor.params_and_grads()
                else:
                    pg = enc_v.params_and_grads() + proj_v.params_and_grads() + actor.params_and_grads()
                opt.step([gp for _, gp in pg])

            def eval_rgb(e_v, p_v, act_m, e_l, domain, target_mode):
                erng = np.random.default_rng(800 + sd)
                succ = 0
                for ep in range(30):
                    base_objs = np.array([[-0.65, -0.65], [-0.65, 0.65], [0.65, -0.65], [0.65, 0.65]])
                    objs = base_objs + erng.uniform(-0.14, 0.14, (4, 2))
                    p_e = erng.uniform(-0.85, 0.85, (2,))
                    tid = (ep % 3) if target_mode == "seen" else 3
                    reached = False
                    for t in range(20):
                        if np.linalg.norm(p_e - objs[tid]) < 0.24:
                            reached = True
                            break
                        im = render_multiobj_rgb(p_e, objs, domain=domain, rng=erng).reshape(1, 256, 3)
                        z = p_v.forward(e_v.forward(im))
                        gc = e_l.forward(cmd_bow[tid][None]) if e_l else llm_embs[tid][None]
                        a = act_m.forward(gc - z)[0] if (e_l is None) else act_m.forward(intact_inputs(z, gc))[0]
                        p_e = p_e + np.clip(a, -0.25, 0.25)
                    if reached:
                        succ += 1
                return 100.0 * succ / 30.0

            res_lang[mname]["seen"].append(eval_rgb(enc_v, proj_v, actor, enc_l, "sim", "seen"))
            res_lang[mname]["zs"].append(eval_rgb(enc_v, proj_v, actor, enc_l, "sim", "zs"))
            if is_equiv:
                trained_equiv = (enc_v, proj_v, actor, eval_rgb)

        # Real-Pixel Sim2Real (dark lighting + 25-deg camera rotation):
        # 9 Real trajectories on seen commands {0,1,2} -> Test ZERO-SHOT on unseen "Blue Square" in Real!
        enc_v0, proj_v0, actor0, eval_rgb = trained_equiv
        o1_r, o2_r, ti_r, a_r, tm_r = collect_rgb(9, "real", [0, 1, 2], np.random.default_rng(900 + sd))
        res_s2r["Zero-Shot\n(No FT)"].append(eval_rgb(enc_v0, proj_v0, actor0, None, "real", "zs"))

        for ft_mode, key in [("trad", "Freeze Up\nFT Down (VLA)"), ("inv", "Freeze Down\nCalib Up (Inv)")]:
            ev = copy.deepcopy(enc_v0); pv = copy.deepcopy(proj_v0); am = copy.deepcopy(actor0)
            pg = am.params_and_grads() if ft_mode == "trad" else (ev.params_and_grads() + pv.params_and_grads())
            opt = Adam([p for p, _ in pg], lr=5e-3, weight_decay=2e-4)
            frng = np.random.default_rng(950 + sd)
            for _ in range(350):
                idx = frng.choice(len(o1_r), min(48, len(o1_r)), replace=False)
                ev.zero_grad(); pv.zero_grad(); am.zero_grad()
                x1, x2, ti, act, tm = o1_r[idx], o2_r[idx], ti_r[idx], a_r[idx], tm_r[idx]
                g = llm_embs[ti]
                z2_c = pv.forward(ev.forward(x2)).copy()
                z1 = pv.forward(ev.forward(x1))
                a_p = am.forward(z2_c - z1)
                dz1_p = -am.backward((2.0 / a_p.size) * (a_p - act) * 0.5)
                a_g = am.forward(g - z1)
                dz1_g = -am.backward((2.0 / a_g.size) * (a_g - act) * 1.0)
                if ft_mode == "inv":
                    sc = 0.8 * (2.0 / max(np.sum(tm), 1.0))
                    ev.backward(pv.backward(dz1_p + dz1_g + sc * (z1 - g) * tm[:, None]))
                    opt.step([gp for _, gp in ev.params_and_grads() + pv.params_and_grads()])
                else:
                    opt.step([gp for _, gp in am.params_and_grads()])
            res_s2r[key].append(eval_rgb(ev, pv, am, None, "real", "zs"))

    return res_lang, res_s2r, sample_imgs


def main():
    t0 = time.time()
    print("=== Real-Pixel (16x16x3 RGB + SpatialSoftmax) Line 1: Occluded Peg-in-Hole (3 seeds) ===")
    r1, imgs1 = run_rgb_line1(seeds=3)
    for k, d in r1.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:30s} | Insertion={np.mean(d['succ']):5.1f}% ± {np.std(d['succ']):4.1f}% | Force H var={np.mean(d['force_var']):5.1f}%")

    print("\n=== Real-Pixel (16x16x3 RGB + SpatialSoftmax) Line 2: Zero-Shot Lang + Sim2Real (3 seeds) ===")
    rl, rs, imgs2 = run_rgb_line2(seeds=3)
    for k, d in rl.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:30s} | Sim-Seen={np.mean(d['seen']):5.1f}% ± {np.std(d['seen']):4.1f}% | Sim-ZeroShot(BlueSq)={np.mean(d['zs']):5.1f}% ± {np.std(d['zs']):4.1f}%")
    print("  --- Real-Domain Zero-Shot 'Blue Square' (9 Real Trajs on Seen Objects Only!) ---")
    for k, v in rs.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:30s} | Real Zero-Shot(BlueSq)={np.mean(v):5.1f}% ± {np.std(v):4.1f}%")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "rgb_pixel_benchmark.png")

    fig = plt.figure(figsize=(16.5, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.45], hspace=0.38, wspace=0.30)

    img_specs = [
        (imgs1["peg_clear"], "RGB Input: Peg Free-Space\n(Clear Vision, Force = 0)"),
        (imgs1["peg_occ"], "RGB Input: Peg Near Contact\n(Gripper Occluded, Force Active)"),
        (imgs2["multi_sim"], "RGB Input: Sim Workspace\n(4 Compositional Objects)"),
        (imgs2["multi_real"], "RGB Input: Real Domain Shift\n(Dark Lighting + 25° Rot)"),
    ]
    for i, (im, title) in enumerate(img_specs):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    gs_bot = gs[1, :].subgridspec(1, 3, wspace=0.28)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    ax = fig.add_subplot(gs_bot[0, 0])
    keys1 = list(r1.keys())
    m1 = [np.mean(r1[k]["succ"]) for k in keys1]
    s1 = [np.std(r1[k]["succ"]) for k in keys1]
    bars = ax.bar(keys1, m1, yerr=s1, capsize=4, color=["#999999", "#D95F02", "#1B9E77"], width=0.55)
    for b, k in zip(bars, keys1):
        extra = f"\n(F-var {np.mean(r1[k]['force_var']):.0f}%)" if k != keys1[0] else ""
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%{extra}", ha="center", fontsize=8.5)
    ax.set_title("A. Real-Pixel Occluded Peg-in-Hole\n(Spatial-Softmax RGB + Sparse Force)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Insertion Success (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)

    ax = fig.add_subplot(gs_bot[0, 1])
    keys_l = list(rl.keys()); x = np.arange(2); w = 0.34
    b1 = ax.bar(x - w/2, [np.mean(rl[k]["seen"]) for k in keys_l], w, yerr=[np.std(rl[k]["seen"]) for k in keys_l], capsize=3, color="#386CB0", label="Seen Instructions")
    b2 = ax.bar(x + w/2, [np.mean(rl[k]["zs"]) for k in keys_l], w, yerr=[np.std(rl[k]["zs"]) for k in keys_l], capsize=3, color="#1B9E77", label="Zero-Shot (Blue Square)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(keys_l, fontsize=9)
    ax.set_title("B. Real-Pixel Zero-Shot Language\n(Compositional Holdout: Blue Square)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Task Success (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    ax = fig.add_subplot(gs_bot[0, 2])
    keys_s = list(rs.keys())
    ms = [np.mean(rs[k]) for k in keys_s]
    ss = [np.std(rs[k]) for k in keys_s]
    bars = ax.bar(keys_s, ms, yerr=ss, capsize=4, color=["#999999", "#D95F02", "#1B9E77"], width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, f"{b.get_height():.0f}%", ha="center", fontsize=9)
    ax.set_title("C. Real-Pixel Sim2Real Zero-Shot\n(9 Real Trajs on Seen -> Unseen BlueSq)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Real-Domain Zero-Shot Success (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)

    plt.savefig(fig_path, bbox_inches="tight")
    print(f"\nSaved RGB pixel benchmark figure to {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
