import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_four_cpu_experiments import (
    Adam, Linear, ReLU, BatchNorm1d, MLP,
    vicreg_loss, sadl_supply_loss, linear_probe_r2,
    intact_inputs, intact_backward
)
from run_remaining_cpu_experiments import info_nce_loss


def effective_rank(X, eps=1e-12):
    """Roy & Vetterli effective rank: exp(entropy of normalized singular values)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = (s * s) / (np.sum(s * s) + eps)
    p = p[p > eps]
    return float(np.exp(-np.sum(p * np.log(p))))


def linear_cka_loss(X, Y, eps=1e-8):
    """Differentiable Linear CKA loss = 1 - CKA(X, Y), returning (loss, dX, cka_val)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    M = Yc.T @ Xc
    G_x = Xc.T @ Xc
    G_y = Yc.T @ Yc

    num = float(np.sum(M * M))
    norm_x = float(np.sqrt(np.sum(G_x * G_x) + eps))
    norm_y = float(np.sqrt(np.sum(G_y * G_y) + eps))
    denom = norm_x * norm_y + eps
    cka = num / denom

    d_num = 2.0 * (Yc @ M)
    d_norm_x = (2.0 / norm_x) * (Xc @ G_x)
    d_cka_dXc = (d_num * denom - num * (d_norm_x * norm_y)) / (denom * denom)
    dX = -(d_cka_dXc - np.mean(d_cka_dXc, axis=0, keepdims=True))
    return float(1.0 - cka), dX, float(cka)


def cosine_align_loss(X, Y_proj, eps=1e-8):
    """1 - mean_i cos(X_i, Y_i), returning (loss, dX, dY, mean_cos)."""
    B = X.shape[0]
    nx = np.sqrt(np.sum(X * X, axis=1, keepdims=True) + eps)
    ny = np.sqrt(np.sum(Y_proj * Y_proj, axis=1, keepdims=True) + eps)
    ux = X / nx
    uy = Y_proj / ny
    cos_vals = np.sum(ux * uy, axis=1, keepdims=True)
    loss = float(1.0 - np.mean(cos_vals))
    dX = -(uy - cos_vals * ux) / (B * nx)
    dY = -(ux - cos_vals * uy) / (B * ny)
    return loss, dX, dY, float(np.mean(cos_vals))


# ==============================================================================
# EXP 8: Physical Tangent-Bundle Grounding (CKA + Cosine + Delta in T_z M_z)
#        TRUE Zero-Shot Counterfactual T-0 Motor Reversal (Visual-Only Actor!)
# ==============================================================================

def run_exp8_tangent_grounding(seeds=3):
    pair_names = [
        "Turn On vs\nTurn Off",
        "Pick Up vs\nPut Down",
        "Push Away vs\nPull Back",
        "Put In vs\nTake Out",
        "Open vs\nClose",
        "Move Left vs\nMove Right",
    ]
    pair_ids = [(8, 9), (4, 5), (2, 3), (6, 7), (10, 11), (0, 1)]

    methods = [
        "Static Frame Align\n(Baseline)",
        "Tangent Cosine-Only\n(Delta z)",
        "Platonic Tangent-CKA\n(SADL+SIGReg+CKA)",
    ]
    res = {
        m: {
            "sr": [], "rev_overall": [], "rev_pairs": np.zeros((seeds, 6)),
            "tan_cos": [], "tan_cka": [], "eff_rank": []
        }
        for m in methods
    }

    for sd in range(seeds):
        rng = np.random.default_rng(2000 + sd)
        W_o = rng.normal(0.0, 0.75, (8, 28))
        bg_o = rng.normal(2.2, 0.3, (1, 28))

        def make_obs(s, dist_v):
            raw = np.hstack([s, dist_v])
            return np.tanh(0.7 * (raw @ W_o)) + bg_o

        concept_axes = rng.normal(0.0, 1.0, (6, 16))
        concept_axes /= np.linalg.norm(concept_axes, axis=1, keepdims=True)
        E_lang = np.zeros((12, 16))
        for p_idx, (t_pos, t_neg) in enumerate(pair_ids):
            base = rng.normal(0.0, 0.25, (16,))
            E_lang[t_pos] = base + concept_axes[p_idx]
            E_lang[t_neg] = base - concept_axes[p_idx]
            E_lang[t_pos] /= np.linalg.norm(E_lang[t_pos])
            E_lang[t_neg] /= np.linalg.norm(E_lang[t_neg])

        def expert_action(s, tid):
            a = np.zeros(5)
            if tid == 0:   a[0] = -0.22
            elif tid == 1: a[0] = +0.22
            elif tid == 2: a[1] = +0.22
            elif tid == 3: a[1] = -0.22
            elif tid == 4: a[2] = +0.22
            elif tid == 5: a[2] = -0.22
            elif tid == 6:
                v = -s[:2]; a[:2] = 0.22 * v / (np.linalg.norm(v) + 1e-6)
            elif tid == 7:
                v = s[:2]; a[:2] = 0.22 * v / (np.linalg.norm(v) + 1e-6)
            elif tid == 8:  a[3] = +0.22
            elif tid == 9:  a[3] = -0.22
            elif tid == 10:
                a[4] = +0.22; a[0] = np.clip(-0.15 * s[0], -0.10, 0.10)
            elif tid == 11:
                a[4] = -0.22; a[0] = np.clip(-0.15 * s[0], -0.10, 0.10)
            return a

        def step_physics(s, a):
            sn = s.copy()
            friction = 0.35 if abs(s[0]) > 0.40 else 1.0
            da = a.copy(); da[4] *= friction
            return np.clip(sn + da, -1.2, 1.2)

        o_t_l, o_n_l, o_end_l, a_l, tid_l = [], [], [], [], []
        for tid in range(12):
            for _ in range(18):
                s = rng.uniform(-0.6, 0.6, (5,))
                if tid in (6, 7) and np.linalg.norm(s[:2]) < 0.25:
                    s[:2] = np.array([0.4, 0.3]) * rng.choice([-1.0, 1.0], size=2)
                dist_v = rng.uniform(-1.0, 1.0, (3,))
                traj_s = [s.copy()]; traj_a = []
                for _ in range(8):
                    a = expert_action(s, tid) + rng.normal(0.0, 0.015, (5,))
                    s = step_physics(s, a)
                    traj_s.append(s.copy()); traj_a.append(a)
                o_end = make_obs(traj_s[-1][None], dist_v[None])[0]
                for t in range(8):
                    o_t_l.append(make_obs(traj_s[t][None], dist_v[None])[0])
                    o_n_l.append(make_obs(traj_s[t + 1][None], dist_v[None])[0])
                    o_end_l.append(o_end)
                    a_l.append(traj_a[t])
                    tid_l.append(tid)

        o_t, o_n, o_end, a_gt = map(np.array, (o_t_l, o_n_l, o_end_l, a_l))
        tids = np.array(tid_l)
        N = len(o_t); z_dim = 12

        vo_t_l, vo_n_l, vtid_l = [], [], []
        for tid in range(12):
            for _ in range(12):
                s = rng.uniform(-0.6, 0.6, (5,))
                if tid in (6, 7) and np.linalg.norm(s[:2]) < 0.25:
                    s[:2] = np.array([0.45, -0.35])
                dv = rng.uniform(-1.0, 1.0, (3,))
                sn = step_physics(s, expert_action(s, tid))
                vo_t_l.append(make_obs(s[None], dv[None])[0])
                vo_n_l.append(make_obs(sn[None], dv[None])[0])
                vtid_l.append(tid)
        vo_t, vo_n, vtids = np.array(vo_t_l), np.array(vo_n_l), np.array(vtid_l)

        for mname in methods:
            mrng = np.random.default_rng(2500 + sd)
            is_static = (mname == methods[0])
            use_cka = (mname == methods[2])

            enc = MLP([Linear(28, 48, mrng, bias_init=0.2), ReLU(), Linear(48, 32, mrng, bias_init=2.0, scale=0.25)])
            proj = MLP([Linear(32, z_dim, mrng), BatchNorm1d(z_dim)])
            lang_proj = MLP([Linear(16, 24, mrng), ReLU(), Linear(24, z_dim, mrng)])
            actor = MLP([Linear(4 * z_dim, 48, mrng), ReLU(), Linear(48, 5, mrng)])

            def get_pg():
                return (
                    enc.params_and_grads()
                    + proj.params_and_grads()
                    + lang_proj.params_and_grads()
                    + actor.params_and_grads()
                )

            opt = Adam([p for p, _ in get_pg()], lr=6e-3, weight_decay=3e-4)

            for _ in range(750):
                idx = mrng.choice(N, 96, replace=False)
                enc.zero_grad(); proj.zero_grad(); lang_proj.zero_grad(); actor.zero_grad()

                xt, xn, xe, act, e_l = o_t[idx], o_n[idx], o_end[idx], a_gt[idx], E_lang[tids[idx]]

                # Forward pass 1: compute z_e_sg and z_n (detached snapshot for actor)
                z_e_sg = proj.forward(enc.forward(xe)).copy()
                h_n_tmp = enc.forward(xn)
                z_n_val = proj.forward(h_n_tmp).copy()

                # Forward pass 2: xt (cached in enc/proj for exact backward wrt xt!)
                h_t = enc.forward(xt)
                z_t = proj.forward(h_t)
                g_l = lang_proj.forward(e_l)

                dz_t = np.zeros_like(z_t)
                dz_n = np.zeros_like(z_n_val)
                dg_l = np.zeros_like(g_l)

                # Visual-only INTACT actor: trained ONLY on physical transitions (z_t, z_{t+1})!
                ap = actor.forward(intact_inputs(z_t, z_n_val))
                dz_a1, dz_a2 = intact_backward(actor.backward((2.0 / ap.size) * (ap - act) * 1.2), z_t, z_n_val)
                dz_t += dz_a1
                dz_n += dz_a2

                if is_static:
                    # Static Endpoint/Frame Alignment: aligns g_l to static endpoint z_end
                    diff_e = g_l - z_e_sg
                    dg_l += (2.0 / diff_e.size) * diff_e * 1.5
                    _, _, dg_c, _ = cosine_align_loss(z_e_sg, g_l)
                    dg_l += 1.0 * dg_c
                else:
                    # SYMMETRIC Tangent-Bundle Grounding:
                    # Backprop through BOTH +z_{t+1} AND -z_t so Delta_z = z_{t+1} - z_t never collapses!
                    delta_z = z_n_val - z_t
                    _, d_dz_cos, dg_cos, _ = cosine_align_loss(delta_z, g_l)
                    d_delta = 0.8 * d_dz_cos
                    dg_l += 1.5 * dg_cos
                    # Delta magnitude matching for g_l (stop-grad into delta_z so g_l matches physical step size)
                    diff_d = g_l - delta_z.copy()
                    dg_l += (2.0 / diff_d.size) * diff_d * 2.5
                    if use_cka:
                        # Linear CKA between physical tangent vectors Delta_z and frozen E_lang!
                        _, d_dz_cka, _ = linear_cka_loss(delta_z, e_l)
                        d_delta = d_delta + 1.2 * d_dz_cka
                    dz_n += d_delta
                    dz_t -= d_delta

                # Backward Pass 1: through xt (with SIGReg/VICReg + Official SADL)
                dl, dz_reg = vicreg_loss(z_t, var_w=1.0, cov_w=0.35)
                dh_t = proj.backward(dz_t + 0.5 * dz_reg)
                _, dh_sadl = sadl_supply_loss(h_t, z_t.copy(), dl)
                enc.backward(dh_t + 0.45 * dh_sadl)

                # Backward Pass 2: symmetric pass through xn!
                if np.any(dz_n != 0.0):
                    _ = proj.forward(enc.forward(xn))
                    enc.backward(proj.backward(dz_n))

                lang_proj.backward(dg_l)
                opt.step([g for _, g in get_pg()])

            enc.set_train(False); proj.set_train(False)

            # 1) Held-out Val Tangent Cosine, Tangent CKA, and SADL Encoder Effective Rank
            Hv = enc.forward(vo_t)
            Zv_t = proj.forward(Hv)
            Zv_n = proj.forward(enc.forward(vo_n))
            Dv = Zv_n - Zv_t
            Gv = lang_proj.forward(E_lang[vtids])
            _, _, _, v_cos = cosine_align_loss(Dv, Gv)
            _, _, v_cka = linear_cka_loss(Dv, E_lang[vtids])
            erank = effective_rank(Hv)

            res[mname]["tan_cos"].append(max(0.0, v_cos) * 100.0)
            res[mname]["tan_cka"].append(max(0.0, v_cka) * 100.0)
            res[mname]["eff_rank"].append(erank)

            # 2) TRUE Zero-Shot Counterfactual T-0 Motor Reversal from IDENTICAL initial obs
            erng = np.random.default_rng(3000 + sd)
            pair_revs = []
            for p_idx, (t_pos, t_neg) in enumerate(pair_ids):
                rev_ok = 0; n_trials = 30
                for _ in range(n_trials):
                    s0 = erng.uniform(-0.55, 0.55, (5,))
                    if p_idx == 3 and np.linalg.norm(s0[:2]) < 0.3:
                        s0[:2] = np.array([0.45, 0.35])
                    dv0 = erng.uniform(-1.0, 1.0, (3,))
                    z0 = proj.forward(enc.forward(make_obs(s0[None], dv0[None])))
                    g_pos = lang_proj.forward(E_lang[t_pos:t_pos+1])
                    g_neg = lang_proj.forward(E_lang[t_neg:t_neg+1])
                    if is_static:
                        a_pos = actor.forward(intact_inputs(z0, g_pos))[0]
                        a_neg = actor.forward(intact_inputs(z0, g_neg))[0]
                    else:
                        a_pos = actor.forward(intact_inputs(z0, z0 + g_pos))[0]
                        a_neg = actor.forward(intact_inputs(z0, z0 + g_neg))[0]
                    gt_pos = expert_action(s0, t_pos)
                    gt_neg = expert_action(s0, t_neg)
                    c_pos = np.dot(a_pos, gt_pos) / (np.linalg.norm(a_pos) * np.linalg.norm(gt_pos) + 1e-8)
                    c_neg = np.dot(a_neg, gt_neg) / (np.linalg.norm(a_neg) * np.linalg.norm(gt_neg) + 1e-8)
                    if c_pos > 0.35 and c_neg > 0.35:
                        rev_ok += 1
                pct = 100.0 * rev_ok / n_trials
                res[mname]["rev_pairs"][sd, p_idx] = pct
                pair_revs.append(pct)
            res[mname]["rev_overall"].append(float(np.mean(pair_revs)))

            # 3) Zero-Shot Closed-Loop Control across all 12 tasks
            succ = 0; total_ep = 120
            for tid in range(12):
                g_t = lang_proj.forward(E_lang[tid:tid+1])
                for _ in range(10):
                    s = erng.uniform(-0.5, 0.5, (5,))
                    if tid in (6, 7) and np.linalg.norm(s[:2]) < 0.3:
                        s[:2] = np.array([0.45, -0.35])
                    s_init = s.copy()
                    dv0 = erng.uniform(-1.0, 1.0, (3,))
                    for _ in range(8):
                        z0 = proj.forward(enc.forward(make_obs(s[None], dv0[None])))
                        if is_static:
                            a = np.clip(actor.forward(intact_inputs(z0, g_t))[0], -0.25, 0.25)
                        else:
                            a = np.clip(actor.forward(intact_inputs(z0, z0 + g_t))[0], -0.25, 0.25)
                        s = step_physics(s, a)
                    ds = s - s_init
                    ok = False
                    if tid == 0: ok = ds[0] < -0.45
                    elif tid == 1: ok = ds[0] > 0.45
                    elif tid == 2: ok = ds[1] > 0.45
                    elif tid == 3: ok = ds[1] < -0.45
                    elif tid == 4: ok = ds[2] > 0.45
                    elif tid == 5: ok = ds[2] < -0.45
                    elif tid == 6: ok = np.linalg.norm(s[:2]) < np.linalg.norm(s_init[:2]) - 0.35
                    elif tid == 7: ok = np.linalg.norm(s[:2]) > np.linalg.norm(s_init[:2]) + 0.35
                    elif tid == 8: ok = ds[3] > 0.45
                    elif tid == 9: ok = ds[3] < -0.45
                    elif tid == 10: ok = ds[4] > 0.40
                    elif tid == 11: ok = ds[4] < -0.40
                    if ok:
                        succ += 1
            res[mname]["sr"].append(100.0 * succ / total_ep)

    return pair_names, res


# ==============================================================================
# EXP 9: 4-Slot Factorized INTACT + Tangent-CKA on 3-Modality Falling Cup
# ==============================================================================

def run_exp9_4slot_multimodal(seeds=3):
    modes = [
        "Single-Vec\n+SADL",
        "Single-Vec\n+InfoNCE",
        "4-Slot + CKA\n+InfoNCE (No Dec)",
        "4-Slot + CKA\n+Light Decoder",
    ]
    res = {m: {"shared": [], "unique": []} for m in modes}

    for sd in range(seeds):
        rng = np.random.default_rng(800 + sd)
        n = 1200; n_tr = 900
        y = rng.uniform(0.0, 2.0, n); v = rng.uniform(-1.5, 1.5, n); E = 0.5 * v * v + 0.98 * y
        s_t = np.stack([y, v, E], axis=1)
        v_n = np.clip(v - 0.98 * 0.15, -2.0, 2.0); y_n = y + v_n * 0.15
        hit = y_n < 0.0; y_n = np.where(hit, -0.7 * y_n, y_n); v_n = np.where(hit, -0.7 * v_n, v_n)
        s_n = np.stack([y_n, v_n, 0.5 * v_n * v_n + 0.98 * y_n], axis=1)

        mods = {}
        for m in ("V", "A", "T"):
            u_t = rng.uniform(-1.0, 1.0, (n, 3))
            u_n = u_t + rng.normal(0.0, 0.04, u_t.shape)
            W1 = rng.normal(0.0, 1.0, (6, 28)); b1 = rng.uniform(-0.8, 0.8, (1, 28))
            W2 = rng.normal(0.0, 0.5, (28, 36)); bg = rng.normal(2.5, 0.4, (1, 36))
            def enc_o(s, u):
                return np.maximum(0.0, np.sin(np.hstack([s, u]) @ W1 + b1)) @ W2 + bg + rng.normal(0.0, 0.06, (n, 36))
            mods[m] = {"o_t": enc_o(s_t, u_t), "o_n": enc_o(s_n, u_n), "u_t": u_t}

        names = ("V", "A", "T")
        for mode in modes:
            mrng = np.random.default_rng(900 + sd)
            is_4slot = ("4-Slot" in mode)
            use_nce = ("InfoNCE" in mode)
            use_dec = ("Decoder" in mode)

            if not is_4slot:
                encs, projs, preds_c, preds_i = {}, {}, {}, {}
                for m in names:
                    encs[m] = MLP([Linear(36, 32, mrng, bias_init=0.3), ReLU(), Linear(32, 16, mrng, bias_init=2.5, scale=0.2)])
                    projs[m] = MLP([Linear(16, 8, mrng), BatchNorm1d(8)])
                    d_in = 4 if use_nce else 8
                    preds_i[m] = MLP([Linear(d_in, 16, mrng), ReLU(), Linear(16, d_in, mrng)])
                    for j in names:
                        if j != m:
                            preds_c[(m, j)] = MLP([Linear(d_in, 16, mrng), ReLU(), Linear(16, d_in, mrng)])

                def get_pg():
                    pg = []
                    for m in names:
                        pg += encs[m].params_and_grads() + projs[m].params_and_grads() + preds_i[m].params_and_grads()
                    for p in preds_c.values():
                        pg += p.params_and_grads()
                    return pg

                opt = Adam([p for p, _ in get_pg()], lr=1.2e-2, weight_decay=5e-3)
                for _ in range(400):
                    idx = mrng.choice(n_tr, 96, replace=False)
                    for m in names:
                        encs[m].zero_grad(); projs[m].zero_grad(); preds_i[m].zero_grad()
                    for p in preds_c.values():
                        p.zero_grad()
                    Z_sg_t = {m: projs[m].forward(encs[m].forward(mods[m]["o_t"][idx])).copy() for m in names}
                    Z_sg_n = {m: projs[m].forward(encs[m].forward(mods[m]["o_n"][idx])).copy() for m in names}
                    H_c = {m: encs[m].forward(mods[m]["o_t"][idx]) for m in names}
                    Z_c = {m: projs[m].forward(H_c[m]) for m in names}
                    dZ = {m: np.zeros_like(Z_c[m]) for m in names}
                    if not use_nce:
                        for i in names:
                            for j in names:
                                if i == j: continue
                                diff = preds_c[(i, j)].forward(Z_c[i]) - Z_sg_t[j]
                                dZ[i] += preds_c[(i, j)].backward((2.0 / diff.size) * diff)
                        for m in names:
                            diff = preds_i[m].forward(Z_c[m]) - Z_sg_n[m]
                            dZ[m] += preds_i[m].backward((2.0 / diff.size) * diff * 1.2)
                    else:
                        for i in names:
                            for j in names:
                                if i == j: continue
                                diff = preds_c[(i, j)].forward(Z_c[i][:, :4]) - Z_sg_t[j][:, :4]
                                dZ[i][:, :4] += preds_c[(i, j)].backward((2.0 / diff.size) * diff * 1.5)
                        for m in names:
                            Zs, Zp = Z_c[m][:, :4], Z_c[m][:, 4:]
                            _, dZp_nce, _ = info_nce_loss(Zp, Z_sg_n[m][:, 4:], temp=0.18)
                            dZ[m][:, 4:] += 2.5 * dZp_nce
                            C_sp = (Zs.T @ Zp) / len(Zs)
                            dZ[m][:, :4] += 1.0 * (2.0 / len(Zs)) * (Zp @ C_sp.T)
                            dZ[m][:, 4:] += 1.0 * (2.0 / len(Zs)) * (Zs @ C_sp)
                    for m in names:
                        dl, dZ_dem = vicreg_loss(Z_c[m], var_w=1.0, cov_w=0.35)
                        dH_p = projs[m].backward(dZ[m] + 0.5 * dZ_dem)
                        _, dH_s = sadl_supply_loss(H_c[m], Z_c[m].copy(), dl)
                        encs[m].backward(dH_p + 0.45 * dH_s)
                    opt.step([g for _, g in get_pg()])

                sh_l, uq_l = [], []
                for m in names:
                    encs[m].set_train(False); projs[m].set_train(False)
                    Z_tr = projs[m].forward(encs[m].forward(mods[m]["o_t"][:n_tr]))
                    Z_te = projs[m].forward(encs[m].forward(mods[m]["o_t"][n_tr:]))
                    sh_l.append(linear_probe_r2(Z_tr, s_t[:n_tr], Z_te, s_t[n_tr:]))
                    uq_l.append(linear_probe_r2(Z_tr, mods[m]["u_t"][:n_tr], Z_te, mods[m]["u_t"][n_tr:]))
                res[mode]["shared"].append(float(np.mean(sh_l)))
                res[mode]["unique"].append(float(np.mean(uq_l)))
            else:
                enc_s, proj_s, enc_p, proj_p, preds_c, decs = {}, {}, {}, {}, {}, {}
                for m in names:
                    enc_s[m] = MLP([Linear(36, 32, mrng, bias_init=0.3), ReLU(), Linear(32, 16, mrng, bias_init=2.5, scale=0.2)])
                    proj_s[m] = MLP([Linear(16, 8, mrng), BatchNorm1d(8)])
                    enc_p[m] = MLP([Linear(36, 32, mrng, bias_init=0.3), ReLU(), Linear(32, 16, mrng, bias_init=2.5, scale=0.2)])
                    proj_p[m] = MLP([Linear(16, 8, mrng), BatchNorm1d(8)])
                    if use_dec:
                        decs[m] = MLP([Linear(16, 32, mrng), ReLU(), Linear(32, 36, mrng)])
                    for j in names:
                        if j != m:
                            preds_c[(m, j)] = MLP([Linear(8, 16, mrng), ReLU(), Linear(16, 8, mrng)])

                def get_pg():
                    pg = []
                    for m in names:
                        pg += (
                            enc_s[m].params_and_grads() + proj_s[m].params_and_grads()
                            + enc_p[m].params_and_grads() + proj_p[m].params_and_grads()
                        )
                        if use_dec:
                            pg += decs[m].params_and_grads()
                    for p in preds_c.values():
                        pg += p.params_and_grads()
                    return pg

                opt = Adam([p for p, _ in get_pg()], lr=1.2e-2, weight_decay=4e-3)
                for _ in range(420):
                    idx = mrng.choice(n_tr, 96, replace=False)
                    for m in names:
                        enc_s[m].zero_grad(); proj_s[m].zero_grad()
                        enc_p[m].zero_grad(); proj_p[m].zero_grad()
                        if use_dec:
                            decs[m].zero_grad()
                    for p in preds_c.values():
                        p.zero_grad()

                    Zs_sg_t = {m: proj_s[m].forward(enc_s[m].forward(mods[m]["o_t"][idx])).copy() for m in names}
                    Zp_sg_n = {m: proj_p[m].forward(enc_p[m].forward(mods[m]["o_n"][idx])).copy() for m in names}

                    Hs_c = {m: enc_s[m].forward(mods[m]["o_t"][idx]) for m in names}
                    Zs_c = {m: proj_s[m].forward(Hs_c[m]) for m in names}
                    Hp_c = {m: enc_p[m].forward(mods[m]["o_t"][idx]) for m in names}
                    Zp_c = {m: proj_p[m].forward(Hp_c[m]) for m in names}

                    dZs = {m: np.zeros_like(Zs_c[m]) for m in names}
                    dZp = {m: np.zeros_like(Zp_c[m]) for m in names}

                    for i in names:
                        for j in names:
                            if i == j: continue
                            diff = preds_c[(i, j)].forward(Zs_c[i]) - Zs_sg_t[j]
                            dZs[i] += preds_c[(i, j)].backward((2.0 / diff.size) * diff * 1.2)
                            _, d_cka, _ = linear_cka_loss(Zs_c[i], Zs_sg_t[j])
                            dZs[i] += 0.6 * d_cka

                    for m in names:
                        if use_nce:
                            _, dZp_nce, _ = info_nce_loss(Zp_c[m], Zp_sg_n[m], temp=0.16)
                            dZp[m] += 2.5 * dZp_nce
                        if use_dec:
                            z_cat = np.hstack([Zs_c[m].copy(), Zp_c[m]])
                            o_hat = decs[m].forward(z_cat)
                            diff_o = o_hat - mods[m]["o_t"][idx]
                            d_cat = decs[m].backward((2.0 / diff_o.size) * diff_o * 4.0)
                            dZp[m] += d_cat[:, 8:]
                        B = len(Zs_c[m])
                        C_sp = (Zs_c[m].copy().T @ Zp_c[m]) / B
                        dZp[m] += 1.2 * (2.0 / B) * (Zs_c[m].copy() @ C_sp)

                    for m in names:
                        dl_s, dZs_reg = vicreg_loss(Zs_c[m], var_w=1.0, cov_w=0.35)
                        dHs = proj_s[m].backward(dZs[m] + 0.5 * dZs_reg)
                        _, dHs_sadl = sadl_supply_loss(Hs_c[m], Zs_c[m].copy(), dl_s)
                        enc_s[m].backward(dHs + 0.45 * dHs_sadl)

                        dl_p, dZp_reg = vicreg_loss(Zp_c[m], var_w=1.0, cov_w=0.35)
                        dHp = proj_p[m].backward(dZp[m] + 0.5 * dZp_reg)
                        _, dHp_sadl = sadl_supply_loss(Hp_c[m], Zp_c[m].copy(), dl_p)
                        enc_p[m].backward(dHp + 0.45 * dHp_sadl)

                    opt.step([g for _, g in get_pg()])

                sh_l, uq_l = [], []
                for m in names:
                    enc_s[m].set_train(False); proj_s[m].set_train(False)
                    enc_p[m].set_train(False); proj_p[m].set_train(False)
                    Z_tr = np.hstack([
                        proj_s[m].forward(enc_s[m].forward(mods[m]["o_t"][:n_tr])),
                        proj_p[m].forward(enc_p[m].forward(mods[m]["o_t"][:n_tr])),
                    ])
                    Z_te = np.hstack([
                        proj_s[m].forward(enc_s[m].forward(mods[m]["o_t"][n_tr:])),
                        proj_p[m].forward(enc_p[m].forward(mods[m]["o_t"][n_tr:])),
                    ])
                    sh_l.append(linear_probe_r2(Z_tr, s_t[:n_tr], Z_te, s_t[n_tr:]))
                    uq_l.append(linear_probe_r2(Z_tr, mods[m]["u_t"][:n_tr], Z_te, mods[m]["u_t"][n_tr:]))
                res[mode]["shared"].append(float(np.mean(sh_l)))
                res[mode]["unique"].append(float(np.mean(uq_l)))

    return res


def main():
    t0 = time.time()
    print("=== Exp 8: Physical Tangent-Bundle Grounding (Symmetric Gradient + Visual-Only Actor, 3 seeds) ===")
    pnames, r8 = run_exp8_tangent_grounding(seeds=3)
    for k, d in r8.items():
        lbl = k.replace("\n", " ")
        print(
            f"  {lbl:38s} | SR={np.mean(d['sr']):5.1f}% | T0-Rev={np.mean(d['rev_overall']):5.1f}% "
            f"| TanCos={np.mean(d['tan_cos']):4.1f} | TanCKA={np.mean(d['tan_cka']):4.1f} | EffRank={np.mean(d['eff_rank']):4.1f}"
        )
    print("\n  Per-Pair Zero-Shot Counterfactual T-0 Reversal (%):")
    for idx, pn in enumerate(pnames):
        pn_c = pn.replace("\n", " ")
        vals = " | ".join(f"{m.split(chr(10))[0]}: {np.mean(r8[m]['rev_pairs'][:, idx]):5.1f}%" for m in r8)
        print(f"    {pn_c:24s} -> {vals}")

    print("\n=== Exp 9: 4-Slot Factorized INTACT + CKA on 3-Modality Falling Cup (3 seeds) ===")
    r9 = run_exp9_4slot_multimodal(seeds=3)
    for k, d in r9.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:32s} | Shared Physics R²={np.mean(d['shared']):.3f} ± {np.std(d['shared']):.3f} | Modality-Unique R²={np.mean(d['unique']):.3f} ± {np.std(d['unique']):.3f}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "platonic_tangent_4slot_verification.png")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Panel A: Exp 8 Scorecard
    ax = axes[0]
    metrics_lbl = ["Zero-Shot\nSR (%)", "Counterfactual\nT-0 Rev (%)", "Held-Out\nTan Cos", "Held-Out\nTan CKA", "SADL Enc\nEff. Rank"]
    mkeys = list(r8.keys())
    cols8 = ["#C44E52", "#4C72B0", "#1B9E77"]
    x = np.arange(len(metrics_lbl)); w = 0.26
    for i, (mk, col) in enumerate(zip(mkeys, cols8)):
        d = r8[mk]
        vals = [
            np.mean(d["sr"]),
            np.mean(d["rev_overall"]),
            np.mean(d["tan_cos"]),
            np.mean(d["tan_cka"]),
            np.mean(d["eff_rank"]),
        ]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=mk.replace("\n", " "), color=col)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(metrics_lbl, fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Score / Percentage / Rank")
    ax.set_title("A. Exp 8: Tangent-Bundle Grounding Scorecard\n(True Zero-Shot Visual-Only INTACT Actor)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 8 Per-Pair Counterfactual T-0 Reversal
    ax = axes[1]
    xp = np.arange(len(pnames)); wp = 0.27
    ax.axhline(50.0, color="#666666", ls="--", lw=1.2, label="Random Chance (50%)")
    for i, (mk, col) in enumerate(zip(mkeys, cols8)):
        means = np.mean(r8[mk]["rev_pairs"], axis=0)
        bars = ax.bar(xp + (i - 1) * wp, means, wp, label=mk.split("\n")[0], color=col)
        for b in bars:
            h = b.get_height()
            if i == 2 or h > 5:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == 2 else "normal")
    ax.set_xticks(xp); ax.set_xticklabels(pnames, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("T-0 Motor Reversal from Identical Obs (%)")
    ax.set_title("B. Exp 8: Zero-Shot T-0 Reversal by Pair\n(Identical Initial State, Antonym Instructions)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 9 4-Slot Factorized Multimodal Bottleneck Fix
    ax = axes[2]
    keys9 = list(r9.keys())
    x9 = np.arange(len(keys9)); w9 = 0.35
    sh_m = [np.mean(r9[k]["shared"]) for k in keys9]
    sh_s = [np.std(r9[k]["shared"]) for k in keys9]
    uq_m = [np.mean(r9[k]["unique"]) for k in keys9]
    uq_s = [np.std(r9[k]["unique"]) for k in keys9]
    b1 = ax.bar(x9 - w9/2, sh_m, w9, yerr=sh_s, capsize=3, label="Shared Physics R²", color="#386CB0")
    b2 = ax.bar(x9 + w9/2, uq_m, w9, yerr=uq_s, capsize=3, label="Modality-Unique R²", color="#E7298A")
    for b, st in zip(b1, sh_s):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + st + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3)
    for b, st in zip(b2, uq_s):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + st + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x9); ax.set_xticklabels(keys9, fontsize=7.9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Linear Probe R² (V / A / T Mean)")
    ax.set_title("C. Exp 9: 4-Slot Factorized INTACT + CKA\nBreaking the Single-Vector Information Bottleneck", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved figure to: {fig_path} (Total time: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
