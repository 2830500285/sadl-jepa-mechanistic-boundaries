import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import shared primitives from run_four_cpu_experiments.py
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_four_cpu_experiments import (
    Adam, Linear, ReLU, BatchNorm1d, MLP,
    vicreg_loss, sadl_supply_loss, linear_probe_r2,
    intact_inputs, intact_backward, fk_2link, jacobian_2link
)


def info_nce_loss(z1, z2, temp=0.15):
    """
    Symmetric InfoNCE (NT-Xent) between positive pairs (z1[i], z2[i]) in batch.
    Returns (loss_val, dz1, dz2) with exact analytical gradients.
    """
    eps = 1e-8
    n1 = np.sqrt(np.sum(z1 * z1, axis=1, keepdims=True) + eps)
    n2 = np.sqrt(np.sum(z2 * z2, axis=1, keepdims=True) + eps)
    u1 = z1 / n1
    u2 = z2 / n2
    B = z1.shape[0]
    logits = (u1 @ u2.T) / temp  # (B, B)

    # Row-wise softmax (z1 -> z2)
    l_row = logits - np.max(logits, axis=1, keepdims=True)
    e_row = np.exp(l_row)
    p_row = e_row / np.sum(e_row, axis=1, keepdims=True)
    loss_row = -np.mean(np.log(np.diag(p_row) + eps))

    # Col-wise softmax (z2 -> z1)
    l_col = logits.T - np.max(logits.T, axis=1, keepdims=True)
    e_col = np.exp(l_col)
    p_col = e_col / np.sum(e_col, axis=1, keepdims=True)
    loss_col = -np.mean(np.log(np.diag(p_col) + eps))

    loss = 0.5 * (loss_row + loss_col)
    I = np.eye(B)
    dlogits = 0.5 * ((p_row - I) / B + (p_col - I).T / B) / temp

    du1 = dlogits @ u2
    du2 = dlogits.T @ u1
    # Backprop through L2 normalization: d(x/||x||) = (du - (du.u)*u) / ||x||
    dz1 = (du1 - np.sum(du1 * u1, axis=1, keepdims=True) * u1) / n1
    dz2 = (du2 - np.sum(du2 * u2, axis=1, keepdims=True) * u2) / n2
    return float(loss), dz1, dz2


def scale_anchor_loss(z, non_term_mask, target_norm=2.0, cov_w=0.25):
    """
    Non-Gaussian radial scale anchor + decorrelation for Lyapunov-INTACT 2.1:
      - Keeps non-terminal states away from trivial z -> 0 collapse (mean ||z|| >= target_norm)
      - Does NOT force mean=0 or Gaussian shape (preserves canonical origin g=0 funnel)
    """
    B, D = z.shape
    m = non_term_mask[:, None]
    n = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + 1e-6)
    # Hinge on individual norm to prevent collapse while allowing smooth funneling
    viol = np.maximum(0.0, target_norm - n) * m
    # Average over active non-terminal samples
    denom = max(np.sum(m), 1.0)
    loss_rad = float(np.sum(viol * viol) / denom)
    dz_rad = (2.0 / denom) * viol * (-z / n)

    # Off-diagonal covariance decorrelation (no mean-centering to preserve origin)
    zc = z - np.mean(z, axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(B - 1, 1)
    cov_off = cov.copy()
    np.fill_diagonal(cov_off, 0.0)
    loss_cov = float(np.sum(cov_off * cov_off) / D)
    dz_cov = (4.0 / (D * max(B - 1, 1))) * (zc @ cov_off)
    return loss_rad + cov_w * loss_cov, dz_rad + cov_w * dz_cov


# ==============================================================================
# EXP 5: Fixing Boundary 1 — Scale-Anchored Multi-Span Lyapunov-INTACT 2.1
#        on Nonlinear Multi-Solution 2-Link Robotic Arm Reacher (3 seeds)
# ==============================================================================

def run_exp5_reacher_fix(seeds=3):
    methods = [
        "LeWM + CEM\n(Online)",
        "INTACT 1.0\n(Gaussian)",
        "Lyapunov 2.0\n(Naive)",
        "Lyapunov 2.1\n(Anchored+Span)",
    ]
    res = {m: {"succ": [], "ms": [], "dist": []} for m in methods}

    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        W_obs = rng.normal(0.0, 0.7, (8, 20))
        bg = rng.normal(1.2, 0.2, (1, 20))

        def make_obs(th, goal_xy):
            ee = fk_2link(th)
            raw = np.array([[np.cos(th[0]), np.sin(th[0]), np.cos(th[1]), np.sin(th[1]),
                             ee[0], ee[1], goal_xy[0], goal_xy[1]]])
            return raw @ W_obs + bg

        # Collect 50 trajectories (exact same data distribution as Exp 1, plus trajectory indices for multi-span)
        o1_l, o2_l, ok_l, a_l, tm_l, dist_l = [], [], [], [], [], []
        for _ in range(50):
            th = rng.uniform([-np.pi, -2.2], [np.pi, 2.2])
            th_g = rng.uniform([-np.pi, -2.2], [np.pi, 2.2])
            goal_xy = fk_2link(th_g)
            traj_obs, traj_a, traj_tm, traj_d = [], [], [], []
            for t in range(18):
                ee = fk_2link(th)
                err = goal_xy - ee
                dist = np.linalg.norm(err)
                J = jacobian_2link(th)
                dth = J.T @ np.linalg.solve(J @ J.T + 0.08 * np.eye(2), err)
                a = np.clip(0.55 * dth, -0.30, 0.30)
                th_n = th + a
                traj_obs.append(make_obs(th, goal_xy)[0])
                traj_a.append(a)
                traj_tm.append(1.0 if (dist < 0.08 or t == 17) else 0.0)
                traj_d.append(dist)
                th = th_n
            traj_obs.append(make_obs(th, goal_xy)[0])
            for t in range(18):
                o1_l.append(traj_obs[t])
                o2_l.append(traj_obs[t + 1])
                k_step = min(t + int(rng.integers(2, 6)), 18)
                ok_l.append(traj_obs[k_step])
                a_l.append(traj_a[t])
                tm_l.append(traj_tm[t])
                dist_l.append(traj_d[t])

        o1, o2, ok, a_t, term, d_gt = map(np.array, (o1_l, o2_l, ok_l, a_l, tm_l, dist_l))
        N = len(o1); z_dim = 8

        # 1) LeWM + CEM
        mrng = np.random.default_rng(200 + sd)
        enc_l = MLP([Linear(20, 48, mrng, bias_init=0.2), ReLU(), Linear(48, 24, mrng, bias_init=1.2)])
        proj_l = MLP([Linear(24, z_dim, mrng), BatchNorm1d(z_dim)])
        pred_l = MLP([Linear(z_dim + 2, 32, mrng), ReLU(), Linear(32, z_dim, mrng)])
        opt_l = Adam([p for p, _ in enc_l.params_and_grads() + proj_l.params_and_grads() + pred_l.params_and_grads()], lr=5e-3, weight_decay=2e-4)
        for _ in range(700):
            idx = mrng.choice(N, 64, replace=False)
            enc_l.zero_grad(); proj_l.zero_grad(); pred_l.zero_grad()
            z2_sg = proj_l.forward(enc_l.forward(o2[idx])).copy()
            h1 = enc_l.forward(o1[idx]); z1 = proj_l.forward(h1)
            diff = pred_l.forward(np.hstack([z1, a_t[idx]])) - z2_sg
            dz1_t = pred_l.backward((2.0 / diff.size) * diff)[:, :z_dim]
            dl, dz1_d = vicreg_loss(z1)
            dh1 = proj_l.backward(dz1_t + 0.5 * dz1_d)
            _, dh1_s = sadl_supply_loss(h1, z1.copy(), dl)
            enc_l.backward(dh1 + 0.35 * dh1_s)
            opt_l.step([g for _, g in enc_l.params_and_grads() + proj_l.params_and_grads() + pred_l.params_and_grads()])
        enc_l.set_train(False); proj_l.set_train(False)

        # 2-4) INTACT variants
        models = {}
        for variant, mname in [("gauss", methods[1]), ("lyap_naive", methods[2]), ("lyap_v21", methods[3])]:
            irng = np.random.default_rng(300 + sd)
            use_bn = (variant == "gauss")
            enc = MLP([Linear(20, 48, irng, bias_init=0.2), ReLU(), Linear(48, 24, irng, bias_init=1.2 if use_bn else 0.1)])
            proj = MLP([Linear(24, z_dim, irng)] + ([BatchNorm1d(z_dim)] if use_bn else []))
            actor = MLP([Linear(4 * z_dim, 40, irng), ReLU(), Linear(40, 2, irng)])
            opt = Adam([p for p, _ in enc.params_and_grads() + proj.params_and_grads() + actor.params_and_grads()], lr=5e-3, weight_decay=2e-4)

            steps = 850 if variant == "lyap_v21" else 750
            for _ in range(steps):
                idx = irng.choice(N, 64, replace=False)
                enc.zero_grad(); proj.zero_grad(); actor.zero_grad()
                x1, x2, xk, act, tm = o1[idx], o2[idx], ok[idx], a_t[idx], term[idx]
                B = len(x1); g0 = np.zeros((B, z_dim))
                z2_c = proj.forward(enc.forward(x2)).copy()
                zk_c = proj.forward(enc.forward(xk)).copy() if variant == "lyap_v21" else None
                h1 = enc.forward(x1); z1 = proj.forward(h1)

                # 1-step INTACT
                a_p = actor.forward(intact_inputs(z1, z2_c))
                dz1_p, _ = intact_backward(actor.backward((2.0 / a_p.size) * (a_p - act) * 0.5), z1, z2_c)
                # Canonical goal INTACT (g=0)
                a_g = actor.forward(intact_inputs(z1, g0))
                dz1_g, _ = intact_backward(actor.backward((2.0 / a_g.size) * (a_g - act) * 1.2), z1, g0)
                dz1 = dz1_p + dz1_g

                if variant == "lyap_v21":
                    # Multi-step span INTACT (z_t, z_{t+k}) -> same immediate action a_t!
                    a_k = actor.forward(intact_inputs(z1, zk_c))
                    dz1_k, _ = intact_backward(actor.backward((2.0 / a_k.size) * (a_k - act) * 0.6), z1, zk_c)
                    dz1 = dz1 + dz1_k

                if variant == "gauss":
                    dl, dz1_r = vicreg_loss(z1)
                    dh1 = proj.backward(dz1 + 0.4 * dz1_r)
                    _, dh1_s = sadl_supply_loss(h1, z1.copy(), dl)
                    enc.backward(dh1 + 0.3 * dh1_s)
                elif variant == "lyap_naive":
                    t_mask = tm[:, None]
                    dz1 += 0.5 * (2.0 / max(np.sum(tm), 1.0)) * t_mask * z1
                    n1 = np.sqrt(np.sum(z1 * z1, axis=1, keepdims=True) + 1e-6)
                    n2 = np.sqrt(np.sum(z2_c * z2_c, axis=1, keepdims=True) + 1e-6)
                    viol = np.maximum(0.0, n2 - 0.88 * n1) * (1.0 - t_mask)
                    dz1 += 0.5 * (2.0 / B) * viol * (-0.88 * z1 / n1)
                    dz2 = 0.5 * (2.0 / B) * viol * (z2_c / n2)
                    dh1 = proj.backward(dz1)
                    _, dh1_s = sadl_supply_loss(h1, z1.copy(), d_loss_val=0.05)
                    enc.backward(dh1 + 0.25 * dh1_s)
                    _ = proj.forward(enc.forward(x2))
                    enc.backward(proj.backward(dz2))
                else:
                    # Lyapunov-INTACT 2.1:
                    # 1. Terminal canonical origin attraction (gentle weight so it doesn't crush multi-solution manifold)
                    t_mask = tm[:, None]
                    dz1 += 0.25 * (2.0 / max(np.sum(tm), 1.0)) * t_mask * z1
                    # 2. Gentle Lyapunov contraction ||z2|| <= 0.94 ||z1||
                    n1 = np.sqrt(np.sum(z1 * z1, axis=1, keepdims=True) + 1e-6)
                    n2 = np.sqrt(np.sum(z2_c * z2_c, axis=1, keepdims=True) + 1e-6)
                    viol = np.maximum(0.0, n2 - 0.94 * n1) * (1.0 - t_mask)
                    dz1 += 0.20 * (2.0 / B) * viol * (-0.94 * z1 / n1)
                    dz2 = 0.20 * (2.0 / B) * viol * (z2_c / n2)
                    # 3. Non-Gaussian Radial Scale Anchor + Covariance Spread (prevents trivial norm collapse!)
                    sa_l, dz1_sa = scale_anchor_loss(z1, 1.0 - tm, target_norm=2.2, cov_w=0.35)
                    dh1 = proj.backward(dz1 + 0.35 * dz1_sa)
                    _, dh1_s = sadl_supply_loss(h1, z1.copy(), d_loss_val=min(sa_l, 1.0))
                    enc.backward(dh1 + 0.30 * dh1_s)
                    _ = proj.forward(enc.forward(x2))
                    enc.backward(proj.backward(dz2))

                opt.step([g for _, g in enc.params_and_grads() + proj.params_and_grads() + actor.params_and_grads()])
            enc.set_train(False); proj.set_train(False)
            models[mname] = (enc, proj, actor)

        def cem_plan(z_cur, z_goal, crng):
            H, K, elite, iters = 4, 40, 8, 4
            mu = np.zeros((H, 2)); std = np.full((H, 2), 0.25)
            for _ in range(iters):
                acts = np.clip(mu[None] + std[None] * crng.normal(size=(K, H, 2)), -0.30, 0.30)
                z = np.repeat(z_cur, K, axis=0)
                for h in range(H):
                    z = pred_l.forward(np.hstack([z, acts[:, h, :]]))
                costs = np.sum((z - z_goal) ** 2, axis=1)
                top = np.argsort(costs)[:elite]
                mu = np.mean(acts[top], axis=0); std = np.std(acts[top], axis=0) + 1e-3
            return mu[0]

        for mname in methods:
            erng = np.random.default_rng(700 + sd)
            succ = 0; step_times = []; final_dists = []
            for _ in range(30):
                th = erng.uniform([-np.pi, -2.2], [np.pi, 2.2])
                th_g = erng.uniform([-np.pi, -2.2], [np.pi, 2.2])
                goal_xy = fk_2link(th_g)
                z_goal = proj_l.forward(enc_l.forward(make_obs(th_g, goal_xy))) if mname == methods[0] else None
                reached = False
                for _ in range(25):
                    if np.linalg.norm(fk_2link(th) - goal_xy) < 0.14:
                        reached = True
                        break
                    obs = make_obs(th, goal_xy)
                    ts = time.perf_counter()
                    if mname == methods[0]:
                        zc = proj_l.forward(enc_l.forward(obs))
                        a = cem_plan(zc, z_goal, erng)
                    else:
                        e, p, act_m = models[mname]
                        zc = p.forward(e.forward(obs))
                        a = np.clip(act_m.forward(intact_inputs(zc, np.zeros_like(zc)))[0], -0.30, 0.30)
                    step_times.append((time.perf_counter() - ts) * 1000.0)
                    th = th + a
                final_dists.append(float(np.linalg.norm(fk_2link(th) - goal_xy)))
                if reached:
                    succ += 1
            res[mname]["succ"].append(100.0 * succ / 30.0)
            res[mname]["ms"].append(float(np.mean(step_times)))
            res[mname]["dist"].append(float(np.mean(final_dists)))

    return res


# ==============================================================================
# EXP 6: Fixing Boundary 2 — Rescuing Modality-Unique Info via
#        Decoder-Free InfoNCE on Z_private vs Lightweight Hybrid Decoder (3 seeds)
# ==============================================================================

def run_exp6_multimodal_fix(seeds=3):
    modes = [
        "+SADL\n(Cross+Intra)",
        "Shared/Private\n(Temporal-only)",
        "Shared/Private\n+ InfoNCE (No Dec)",
        "Shared/Private\n+ Hybrid Decoder",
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
            use_factor = (mode != modes[0])
            use_nce = (mode == modes[2])
            use_dec = (mode == modes[3])

            encs, projs, preds_c, preds_i, decs = {}, {}, {}, {}, {}
            for m in names:
                encs[m] = MLP([Linear(36, 32, mrng, bias_init=0.3), ReLU(), Linear(32, 16, mrng, bias_init=2.5, scale=0.2)])
                projs[m] = MLP([Linear(16, 8, mrng), BatchNorm1d(8)])
                d_in = 4 if use_factor else 8
                preds_i[m] = MLP([Linear(d_in, 16, mrng), ReLU(), Linear(16, d_in, mrng)])
                if use_dec:
                    decs[m] = MLP([Linear(8, 24, mrng), ReLU(), Linear(24, 36, mrng)])
                for j in names:
                    if j != m:
                        preds_c[(m, j)] = MLP([Linear(d_in, 16, mrng), ReLU(), Linear(16, d_in, mrng)])

            def get_pg():
                pg = []
                for m in names:
                    pg += encs[m].params_and_grads() + projs[m].params_and_grads() + preds_i[m].params_and_grads()
                    if use_dec:
                        pg += decs[m].params_and_grads()
                for p in preds_c.values():
                    pg += p.params_and_grads()
                return pg

            opt = Adam([p for p, _ in get_pg()], lr=1.2e-2, weight_decay=5e-3)

            for _ in range(420):
                idx = mrng.choice(n_tr, 96, replace=False)
                for m in names:
                    encs[m].zero_grad(); projs[m].zero_grad(); preds_i[m].zero_grad()
                    if use_dec:
                        decs[m].zero_grad()
                for p in preds_c.values():
                    p.zero_grad()

                Z_sg_t, Z_sg_n = {}, {}
                for m in names:
                    Z_sg_t[m] = projs[m].forward(encs[m].forward(mods[m]["o_t"][idx])).copy()
                    Z_sg_n[m] = projs[m].forward(encs[m].forward(mods[m]["o_n"][idx])).copy()

                H_c, Z_c = {}, {}
                for m in names:
                    H_c[m] = encs[m].forward(mods[m]["o_t"][idx])
                    Z_c[m] = projs[m].forward(H_c[m])

                dZ_acc = {m: np.zeros_like(Z_c[m]) for m in names}

                if not use_factor:
                    for i in names:
                        for j in names:
                            if i == j: continue
                            diff = preds_c[(i, j)].forward(Z_c[i]) - Z_sg_t[j]
                            dZ_acc[i] += preds_c[(i, j)].backward((2.0 / diff.size) * diff)
                    for m in names:
                        diff = preds_i[m].forward(Z_c[m]) - Z_sg_n[m]
                        dZ_acc[m] += preds_i[m].backward((2.0 / diff.size) * diff * 1.2)
                else:
                    # 1. Cross-modal prediction on Z_s (0:4)
                    for i in names:
                        for j in names:
                            if i == j: continue
                            diff = preds_c[(i, j)].forward(Z_c[i][:, :4]) - Z_sg_t[j][:, :4]
                            dZ_acc[i][:, :4] += preds_c[(i, j)].backward((2.0 / diff.size) * diff * 1.5)
                    # 2. Private branch supervision on Z_p (4:8)
                    for m in names:
                        Zs = Z_c[m][:, :4]; Zp = Z_c[m][:, 4:]
                        B = len(Zs)
                        if use_nce:
                            # Decoder-free instance-level InfoNCE between Z_p(t) and Z_p(t+1)!
                            _, dZp_nce, _ = info_nce_loss(Zp, Z_sg_n[m][:, 4:], temp=0.18)
                            dZ_acc[m][:, 4:] += 2.5 * dZp_nce
                        elif use_dec:
                            # Lightweight hybrid decoder from full Z = [Z_s, Z_p] -> o_t
                            o_hat = decs[m].forward(Z_c[m])
                            diff_o = o_hat - mods[m]["o_t"][idx]
                            dZ_acc[m] += decs[m].backward((2.0 / diff_o.size) * diff_o * 3.0)
                        else:
                            # Temporal-only self-prediction on Z_p
                            diff = preds_i[m].forward(Zp) - Z_sg_n[m][:, 4:]
                            dZ_acc[m][:, 4:] += preds_i[m].backward((2.0 / diff.size) * diff * 2.0)

                        # 3. Orthogonality between Z_s and Z_p
                        C_sp = (Zs.T @ Zp) / B
                        dZ_acc[m][:, :4] += 1.0 * (2.0 / B) * (Zp @ C_sp.T)
                        dZ_acc[m][:, 4:] += 1.0 * (2.0 / B) * (Zs @ C_sp)

                for m in names:
                    dl, dZ_dem = vicreg_loss(Z_c[m], var_w=1.0, cov_w=0.35)
                    dH_p = projs[m].backward(dZ_acc[m] + 0.5 * dZ_dem)
                    _, dH_s = sadl_supply_loss(H_c[m], Z_c[m].copy(), dl)
                    encs[m].backward(dH_p + 0.45 * dH_s)

                opt.step([g for _, g in get_pg()])

            sh_list, uq_list = [], []
            for m in names:
                encs[m].set_train(False); projs[m].set_train(False)
                Z_tr = projs[m].forward(encs[m].forward(mods[m]["o_t"][:n_tr]))
                Z_te = projs[m].forward(encs[m].forward(mods[m]["o_t"][n_tr:]))
                sh_list.append(linear_probe_r2(Z_tr, s_t[:n_tr], Z_te, s_t[n_tr:]))
                uq_list.append(linear_probe_r2(Z_tr, mods[m]["u_t"][:n_tr], Z_te, mods[m]["u_t"][n_tr:]))
            res[mode]["shared"].append(float(np.mean(sh_list)))
            res[mode]["unique"].append(float(np.mean(uq_list)))

    return res


# ==============================================================================
# EXP 7: Multi-Round Recursive Sim2Real Self-Calibration (RSI-INTACT)
#        Across 3 Sequential Domain Shifts (20 few-shot transitions/round, 3 seeds)
# ==============================================================================

def run_exp7_recursive_rsi(seeds=3):
    """
    Tests Pillar 4 ('Recursive Self-Improvement / Upstream Calibration') under
    3 sequential real-world domain shifts:
      Round 0: Sim Source Domain
      Round 1: Camera Lighting + Bias Shift
      Round 2: Camera 35-deg Rotation + Scale Shift
      Round 3: Combined Rotation + Lighting + Nonlinear Distortion
    Compares (using only 25 few-shot transitions per shift):
      1. Zero-Shot (No Calibration)
      2. Standard Fine-tune (Freeze Upstream Encoder, Fine-tune Downstream Actor)
      3. Inverted RSI-INTACT (Freeze Downstream Z/Actor, Calibrate Upstream Encoder)
    """
    methods = ["Zero-Shot\n(No Calib.)", "Standard FT\n(Freeze Up, Tune Down)", "Inverted RSI-INTACT\n(Calib. Up, Freeze Down)"]
    rounds = ["R0: Sim", "R1: Bias", "R2: Rot+Scale", "R3: Combined"]
    res = {m: np.zeros((seeds, len(rounds))) for m in methods}

    for sd in range(seeds):
        rng = np.random.default_rng(1200 + sd)
        W_sim = rng.normal(0.0, 0.8, (2, 16))
        bg_sim = rng.normal(0.8, 0.2, (1, 16))

        # Define 4 domain observation maps
        th_rot = np.deg2rad(35.0)
        R_mat = np.array([[np.cos(th_rot), -np.sin(th_rot)], [np.sin(th_rot), np.cos(th_rot)]])
        W_shift1 = W_sim * 1.15
        bg_shift1 = bg_sim + rng.normal(0.9, 0.3, (1, 16))
        W_shift2 = (R_mat @ W_sim) * 0.80
        bg_shift2 = bg_sim - rng.normal(0.6, 0.2, (1, 16))
        W_shift3 = (R_mat @ W_sim) * 1.25 + rng.normal(0.0, 0.15, (2, 16))
        bg_shift3 = bg_sim + rng.normal(1.2, 0.4, (1, 16))

        def make_dom_obs(xy, r_idx):
            if r_idx == 0:
                return xy @ W_sim + bg_sim
            elif r_idx == 1:
                return xy @ W_shift1 + bg_shift1
            elif r_idx == 2:
                return xy @ W_shift2 + bg_shift2
            else:
                return np.tanh(0.6 * (xy @ W_shift3)) * 1.8 + bg_shift3

        # Pretrain base Lyapunov-INTACT policy in Sim (R0)
        o1_l, o2_l, a_l, tm_l = [], [], [], []
        for _ in range(50):
            p = rng.uniform(-0.8, 0.8, (2,))
            for _ in range(14):
                a = np.clip(-0.45 * p, -0.22, 0.22)
                pn = p + a
                o1_l.append(make_dom_obs(p[None], 0)[0])
                o2_l.append(make_dom_obs(pn[None], 0)[0])
                a_l.append(a)
                tm_l.append(1.0 if np.linalg.norm(p) < 0.08 else 0.0)
                p = pn
        o1, o2, a_t, term = map(np.array, (o1_l, o2_l, a_l, tm_l))
        z_dim = 6

        def clone_net(layers_src):
            new_layers = []
            for l in layers_src:
                if isinstance(l, Linear):
                    nl = Linear(l.W.shape[0], l.W.shape[1], rng)
                    nl.W = l.W.copy(); nl.b = l.b.copy()
                    new_layers.append(nl)
                elif isinstance(l, ReLU):
                    new_layers.append(ReLU())
            return MLP(new_layers)

        enc0 = MLP([Linear(16, 32, rng, bias_init=0.1), ReLU(), Linear(32, 16, rng, bias_init=0.05)])
        proj0 = MLP([Linear(16, z_dim, rng)])
        actor0 = MLP([Linear(4 * z_dim, 32, rng), ReLU(), Linear(32, 2, rng)])
        opt0 = Adam([p for p, _ in enc0.params_and_grads() + proj0.params_and_grads() + actor0.params_and_grads()], lr=5e-3, weight_decay=2e-4)

        for _ in range(600):
            idx = rng.choice(len(o1), 64, replace=False)
            enc0.zero_grad(); proj0.zero_grad(); actor0.zero_grad()
            x1, x2, act, tm = o1[idx], o2[idx], a_t[idx], term[idx]
            B = len(x1); g0 = np.zeros((B, z_dim))
            z2_c = proj0.forward(enc0.forward(x2)).copy()
            h1 = enc0.forward(x1); z1 = proj0.forward(h1)
            a_p = actor0.forward(intact_inputs(z1, z2_c))
            dz1_p, _ = intact_backward(actor0.backward((2.0 / a_p.size) * (a_p - act) * 0.5), z1, z2_c)
            a_g = actor0.forward(intact_inputs(z1, g0))
            dz1_g, _ = intact_backward(actor0.backward((2.0 / a_g.size) * (a_g - act) * 1.0), z1, g0)
            t_mask = tm[:, None]
            dz1 = dz1_p + dz1_g + 0.5 * (2.0 / max(np.sum(tm), 1.0)) * t_mask * z1
            sa_l, dz1_sa = scale_anchor_loss(z1, 1.0 - tm, target_norm=1.8, cov_w=0.25)
            dh1 = proj0.backward(dz1 + 0.3 * dz1_sa)
            _, dh1_s = sadl_supply_loss(h1, z1.copy(), d_loss_val=min(sa_l, 1.0))
            enc0.backward(dh1 + 0.25 * dh1_s)
            opt0.step([g for _, g in enc0.params_and_grads() + proj0.params_and_grads() + actor0.params_and_grads()])

        def eval_domain(enc, proj, actor, r_idx):
            erng = np.random.default_rng(1500 + sd * 10 + r_idx)
            succ = 0
            for _ in range(40):
                p = erng.uniform(-1.0, 1.0, (2,))
                for _ in range(25):
                    if np.linalg.norm(p) < 0.14:
                        succ += 1
                        break
                    zc = proj.forward(enc.forward(make_dom_obs(p[None], r_idx)))
                    a = np.clip(actor.forward(intact_inputs(zc, np.zeros_like(zc)))[0], -0.22, 0.22)
                    p = p + a
            return 100.0 * succ / 40.0

        # Clone 3 independent persistent agents that evolve sequentially across R0 -> R1 -> R2 -> R3
        agents = {
            m: (clone_net(enc0.layers), clone_net(proj0.layers), clone_net(actor0.layers))
            for m in methods
        }

        for r_idx in range(len(rounds)):
            if r_idx > 0:
                # Collect ONLY 25 few-shot calibration transitions in the new shifted domain!
                crng = np.random.default_rng(1800 + sd * 10 + r_idx)
                p_fs = crng.uniform(-0.8, 0.8, (25, 2))
                a_fs = np.clip(-0.45 * p_fs, -0.22, 0.22)
                pn_fs = p_fs + a_fs
                x1_fs = make_dom_obs(p_fs, r_idx)
                x2_fs = make_dom_obs(pn_fs, r_idx)
                g0_fs = np.zeros((25, z_dim))

                # Method 2: Standard Fine-tune (Freeze Upstream enc/proj, Tune Downstream actor)
                e2, p2, a2 = agents[methods[1]]
                opt2 = Adam([p for p, _ in a2.params_and_grads()], lr=6e-3)
                z1_f = p2.forward(e2.forward(x1_fs)).copy()
                z2_f = p2.forward(e2.forward(x2_fs)).copy()
                for _ in range(180):
                    a2.zero_grad()
                    ap = a2.forward(intact_inputs(z1_f, z2_f))
                    a2.backward((2.0 / ap.size) * (ap - a_fs) * 0.5)
                    ag = a2.forward(intact_inputs(z1_f, g0_fs))
                    a2.backward((2.0 / ag.size) * (ag - a_fs) * 1.0)
                    opt2.step([g for _, g in a2.params_and_grads()])

                # Method 3: Inverted RSI-INTACT (Freeze Downstream actor, Calibrate Upstream enc+proj!)
                e3, p3, a3 = agents[methods[2]]
                opt3 = Adam([p for p, _ in e3.params_and_grads() + p3.params_and_grads()], lr=6e-3)
                for _ in range(180):
                    e3.zero_grad(); p3.zero_grad(); a3.zero_grad()
                    z2_c = p3.forward(e3.forward(x2_fs)).copy()
                    h1 = e3.forward(x1_fs); z1 = p3.forward(h1)
                    ap = a3.forward(intact_inputs(z1, z2_c))
                    dz1_p, _ = intact_backward(a3.backward((2.0 / ap.size) * (ap - a_fs) * 0.5), z1, z2_c)
                    ag = a3.forward(intact_inputs(z1, g0_fs))
                    dz1_g, _ = intact_backward(a3.backward((2.0 / ag.size) * (ag - a_fs) * 1.0), z1, g0_fs)
                    dh1 = p3.backward(dz1_p + dz1_g)
                    _, dh1_s = sadl_supply_loss(h1, z1.copy(), d_loss_val=0.05)
                    e3.backward(dh1 + 0.15 * dh1_s)
                    opt3.step([g for _, g in e3.params_and_grads() + p3.params_and_grads()])

            for m in methods:
                res[m][sd, r_idx] = eval_domain(*agents[m], r_idx)

    return rounds, res


def main():
    t0 = time.time()
    print("=== Exp 5: Fixing Boundary 1 (Scale-Anchored Multi-Span Lyapunov-INTACT 2.1, 3 seeds) ===")
    r5 = run_exp5_reacher_fix(seeds=3)
    for k, d in r5.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:32s} | Success={np.mean(d['succ']):5.1f}% ± {np.std(d['succ']):4.1f}% | FinalDist={np.mean(d['dist']):.3f} | Latency={np.mean(d['ms']):6.3f} ms")

    print("\n=== Exp 6: Fixing Boundary 2 (InfoNCE vs Hybrid Decoder on Z_private, 3 seeds) ===")
    r6 = run_exp6_multimodal_fix(seeds=3)
    for k, d in r6.items():
        lbl = k.replace("\n", " ")
        print(f"  {lbl:32s} | Shared Physics R²={np.mean(d['shared']):.3f} ± {np.std(d['shared']):.3f} | Modality-Unique R²={np.mean(d['unique']):.3f} ± {np.std(d['unique']):.3f}")

    print("\n=== Exp 7: Multi-Round Recursive Sim2Real Self-Calibration (RSI-INTACT, 3 seeds) ===")
    rounds, r7 = run_exp7_recursive_rsi(seeds=3)
    for k, arr in r7.items():
        lbl = k.replace("\n", " ")
        vals = " | ".join(f"{rounds[i]}: {np.mean(arr[:, i]):5.1f}%" for i in range(len(rounds)))
        print(f"  {lbl:36s} | {vals}")

    # ==========================================================================
    # Plot Clean 1x3 Publication-Grade Figure (zero overlapping labels!)
    # ==========================================================================
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "remaining_cpu_experiments.png")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # Panel A: Exp 5 — 2-Link Reacher Boundary 1 Fix
    ax = axes[0]
    keys5 = list(r5.keys())
    m_s = [np.mean(r5[k]["succ"]) for k in keys5]
    s_s = [np.std(r5[k]["succ"]) for k in keys5]
    m_ms = [np.mean(r5[k]["ms"]) for k in keys5]
    colors5 = ["#7570B3", "#D95F02", "#999999", "#1B9E77"]
    bars = ax.bar(keys5, m_s, yerr=s_s, capsize=4, color=colors5, width=0.55)
    for b, st, ms in zip(bars, s_s, m_ms):
        y_pos = b.get_height() + st + 3.0
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{b.get_height():.1f}%\n({ms:.2f} ms)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("A. Exp 5: Boundary 1 Fix (2-Link Reacher)\nScale-Anchored + Multi-Span Lyapunov 2.1", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Closed-Loop Reach Success (%)")
    ax.set_ylim(0, max(m_s) + max(s_s) + 28)
    ax.tick_params(axis="x", labelsize=8.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 6 — Multimodal Boundary 2 Fix
    ax = axes[1]
    keys6 = list(r6.keys())
    x = np.arange(len(keys6)); w = 0.35
    sh_m = [np.mean(r6[k]["shared"]) for k in keys6]
    sh_s = [np.std(r6[k]["shared"]) for k in keys6]
    uq_m = [np.mean(r6[k]["unique"]) for k in keys6]
    uq_s = [np.std(r6[k]["unique"]) for k in keys6]
    b1 = ax.bar(x - w/2, sh_m, w, yerr=sh_s, capsize=3, label="Shared Physics R²", color="#386CB0")
    b2 = ax.bar(x + w/2, uq_m, w, yerr=uq_s, capsize=3, label="Modality-Unique R²", color="#E7298A")
    for b, st in zip(b1, sh_s):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + st + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3)
    for b, st in zip(b2, uq_s):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + st + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(keys6, fontsize=8.0)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Linear Probe R² (V / A / T Mean)")
    ax.set_title("B. Exp 6: Boundary 2 Fix (3-Modality Cup)\nInfoNCE vs Hybrid Decoder on Z_private", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 7 — Multi-Round Recursive RSI-INTACT
    ax = axes[2]
    colors7 = ["#999999", "#D95F02", "#1B9E77"]
    markers7 = ["o", "s", "^"]
    rx = np.arange(len(rounds))
    for (k, arr), col, mk in zip(r7.items(), colors7, markers7):
        means = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0)
        ax.plot(rx, means, marker=mk, lw=2.3, markersize=7, color=col, label=k.replace("\n", " "))
        ax.fill_between(rx, np.clip(means - stds, 0, 100), np.clip(means + stds, 0, 100), color=col, alpha=0.14)
        for xi, ym in zip(rx, means):
            if xi == len(rounds) - 1:
                ax.text(xi + 0.06, ym, f"{ym:.0f}%", va="center", fontsize=8.5, color=col, fontweight="bold")
    ax.set_xticks(rx); ax.set_xticklabels(rounds, fontsize=8.5)
    ax.set_xlim(-0.2, 3.45)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Closed-Loop Success (%)")
    ax.set_title("C. Exp 7: Multi-Round Recursive Sim2Real\n(25 Few-Shot Transitions / Domain Shift)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved figure to: {fig_path} (Total time: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
