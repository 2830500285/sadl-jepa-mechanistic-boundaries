"""
GPU-Ready PyTorch Research Codebase for Two Open Research Lines:
  Line 1: Per-Modality SADL 2.0 for Sparse Tactile/Force + Occluded RGB Control
  Line 2: Equivariant Lyapunov-INTACT + Inverted Sim2Real Calibration + Zero-Shot Language Steering

Zero external dependencies beyond PyTorch (torch >= 2.0).
Drop directly into PushT, RoboTwin, LIBERO, Meta-World, or TacSL pipelines.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Core Loss: Differentiable SADL (Supply And Demand Loss)
# ==============================================================================

class SADLSupplyLoss(nn.Module):
    """
    One-sided Supply-And-Demand Loss (Sun et al., 2026) generalized for both
    rigid Demand Regularizers (SADL 1.0) and downstream-shaped latent spaces (SADL 2.0).

    - Reads detached demand capacity q from projector output Z.
    - Measures encoder supply capacity k = min(k_exc, k_tr) from encoder H.
    - Penalizes H ONLY when supply falls short of demand: S = [log(q+eps) - log(k+eps)]_+^2.
    - Zero extra trainable parameters, zero architecture changes.
    """

    def __init__(self, eps: float = 1e-6, cca_reg: float = 1e-3, use_cca: bool = True):
        super().__init__()
        self.eps = eps
        self.cca_reg = cca_reg
        self.use_cca = use_cca

    @staticmethod
    def _energy_and_spread(X: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, D = X.shape
        Xc = X - X.mean(dim=0, keepdim=True)
        var_energy = (Xc * Xc).sum()
        tot_energy = (X * X).sum() + eps
        r_var = var_energy / tot_energy
        cov = (Xc.T @ Xc) / max(N, 1)
        tr = torch.trace(cov)
        tr2 = (cov * cov).sum() + eps
        spread = ((tr * tr) / tr2) / float(D)
        return r_var, spread, cov

    def forward(
        self,
        H: torch.Tensor,
        Z: torch.Tensor,
        demand_reg_loss: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        Z_sg = Z.detach()
        N, Dh = H.shape
        _, Dz = Z_sg.shape

        # 1. Detached Demand capacity q from Z
        with torch.no_grad():
            r_Z, spread_Z, C_ZZ = self._energy_and_spread(Z_sg, self.eps)
            q_exc = r_Z * spread_Z
            q_reg = torch.exp(torch.tensor(-min(float(demand_reg_loss), 10.0), device=H.device, dtype=H.dtype))
            q = torch.clamp(q_reg * q_exc, min=self.eps, max=1.0)

        # 2. Differentiable Supply capacity k from H
        r_H, spread_H, C_HH = self._energy_and_spread(H, self.eps)
        k_exc = r_H * spread_H

        if self.use_cca:
            Hc = H - H.mean(dim=0, keepdim=True)
            Zc = Z_sg - Z_sg.mean(dim=0, keepdim=True)
            C_HZ = (Hc.T @ Zc) / max(N, 1)
            eye_h = torch.eye(Dh, device=H.device, dtype=H.dtype)
            eye_z = torch.eye(Dz, device=H.device, dtype=H.dtype)
            A = C_HH + self.cca_reg * eye_h
            B = C_ZZ + self.cca_reg * eye_z
            # Regularized canonical correlation transmission
            T1 = torch.linalg.solve(B, C_HZ.T)      # (Dz, Dh)
            M = torch.linalg.solve(A, C_HZ @ T1)    # (Dh, Dh)
            k_tr = torch.clamp(torch.trace(M) / float(min(Dh, Dz)), min=self.eps, max=1.0)
            k = torch.minimum(k_exc, k_tr)
        else:
            k_tr = k_exc.detach()
            k = k_exc

        k = torch.clamp(k, min=self.eps)
        deficit = F.relu(torch.log(q + self.eps) - torch.log(k + self.eps))
        loss = deficit * deficit

        metrics = {
            "sadl_loss": float(loss.detach().item()),
            "demand_q": float(q.item()),
            "supply_k": float(k.detach().item()),
            "H_var_energy": float(r_H.detach().item()),
            "Z_var_energy": float(r_Z.item()),
        }
        return loss, metrics


# ==============================================================================
# 2. Visual & Tactile Encoders (Spatial-Softmax CNN + Sparse Force MLP)
# ==============================================================================

class SpatialSoftmax(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W) -> (B, 2*C) expected (x, y) keypoints in [-1, 1]
        B, C, H, W = feat.shape
        device, dtype = feat.device, feat.dtype
        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        probs = F.softmax(feat.reshape(B, C, -1) / self.temperature, dim=-1)
        exp_x = (probs * grid_x.reshape(1, 1, -1)).sum(dim=-1)
        exp_y = (probs * grid_y.reshape(1, 1, -1)).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class RGBSpatialEncoder(nn.Module):
    """Lightweight Conv + SpatialSoftmax RGB Encoder (swap in ResNet18/ViT for 224x224)."""

    def __init__(self, in_channels: int = 3, num_kp: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.spatial_softmax = SpatialSoftmax(temperature=0.5)
        self.head = nn.Sequential(
            nn.Linear(2 * num_kp, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        kp = self.spatial_softmax(self.conv(rgb))
        return self.head(kp)  # H_v


class SparseForceEncoder(nn.Module):
    """Encoder for sparse 6-DoF Force/Torque or tactile array readings."""

    def __init__(self, force_dim: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(force_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, hidden_dim),
        )

    def forward(self, force: torch.Tensor) -> torch.Tensor:
        return self.net(force)  # H_f


# ==============================================================================
# 3. Line 1 & Line 2 Unified Architecture:
#    Per-Modality SADL + Equivariant Lyapunov-INTACT + Inverted Calibration
# ==============================================================================

class EquivariantLyapunovINTACT(nn.Module):
    """
    Unified architecture supporting:
      1. Line 1 (Multimodal Contact-Rich Control): RGB + optional Sparse Force/Tactile
         with per-modality SADL anti-dominance guard.
      2. Line 2 (Zero-Shot Compositional Language & Sim2Real Inverted Calibration):
         - Frozen pretrained LLM/CLIP compositional goal g (or canonical origin g=0 for single-task)
         - Translation-Equivariant INTACT operator: A(z_anchor - z_t) -> action
         - Lyapunov contraction: ||z_{t+1} - g|| <= gamma * ||z_t - g|| and ||z_term - g|| -> 0
         - Inverted fine-tuning: freeze_downstream_for_calibration() vs freeze_upstream_vla()
    """

    def __init__(
        self,
        action_dim: int = 7,
        z_dim: int = 64,
        hidden_dim: int = 128,
        use_force: bool = False,
        force_dim: int = 6,
        use_bn_projector: bool = True,
        equivariant_actor: bool = True,
        lyapunov_gamma: float = 0.90,
        lam_sadl_vis: float = 0.3,
        lam_sadl_force: float = 0.5,
        lam_lyap: float = 0.5,
        lam_term: float = 0.8,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.use_force = use_force
        self.equivariant_actor = equivariant_actor
        self.lyapunov_gamma = lyapunov_gamma
        self.lam_sadl_vis = lam_sadl_vis
        self.lam_sadl_force = lam_sadl_force
        self.lam_lyap = lam_lyap
        self.lam_term = lam_term

        # Upstream Modality Encoders & Projectors
        self.enc_vis = RGBSpatialEncoder(in_channels=3, num_kp=32, hidden_dim=hidden_dim)
        self.proj_vis = nn.Sequential(
            nn.Linear(hidden_dim, z_dim),
            nn.BatchNorm1d(z_dim) if use_bn_projector else nn.Identity(),
        )

        if use_force:
            self.enc_force = SparseForceEncoder(force_dim=force_dim, hidden_dim=hidden_dim)
            self.proj_force = nn.Sequential(
                nn.Linear(hidden_dim, z_dim),
                nn.BatchNorm1d(z_dim) if use_bn_projector else nn.Identity(),
            )

        # Downstream Shared INTACT Action Operator
        actor_in_dim = z_dim if equivariant_actor else 4 * z_dim
        self.actor = nn.Sequential(
            nn.Linear(actor_in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, action_dim),
        )

        self.sadl = SADLSupplyLoss(use_cca=True)

    def encode(
        self,
        rgb: torch.Tensor,
        force: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_v = self.enc_vis(rgb)
        z_v = self.proj_vis(h_v)
        aux = {"h_v": h_v, "z_v": z_v}
        if self.use_force and force is not None:
            h_f = self.enc_force(force)
            z_f = self.proj_force(h_f)
            aux["h_f"] = h_f
            aux["z_f"] = z_f
            z = z_v + z_f
        else:
            z = z_v
        return z, aux

    def predict_action(self, z_t: torch.Tensor, z_anchor: torch.Tensor) -> torch.Tensor:
        if self.equivariant_actor:
            # Translation-equivariant operator A(z_anchor - z_t) preserves compositional vector arithmetic!
            return self.actor(z_anchor - z_t)
        else:
            # Standard 4-slot INTACT interaction
            inp = torch.cat([z_t, z_anchor, z_anchor - z_t, z_t * z_anchor], dim=-1)
            return self.actor(inp)

    def compute_loss(
        self,
        rgb_t: torch.Tensor,
        rgb_next: torch.Tensor,
        action_t: torch.Tensor,
        is_terminal: torch.Tensor,
        force_t: Optional[torch.Tensor] = None,
        force_next: Optional[torch.Tensor] = None,
        goal_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = rgb_t.shape[0]
        if goal_emb is None:
            # Single-task canonical origin attractor g = 0
            g = torch.zeros((B, self.z_dim), device=rgb_t.device, dtype=rgb_t.dtype)
        else:
            # Multi-task frozen compositional LLM/CLIP goal attractor
            g = goal_emb.detach()

        z_t, aux_t = self.encode(rgb_t, force_t)
        z_next, _ = self.encode(rgb_next, force_next)

        # 1. Shared INTACT operator: single-step physical transition + long-horizon goal intent
        a_phys = self.predict_action(z_t, z_next.detach())
        a_goal = self.predict_action(z_t, g)
        loss_phys = F.mse_loss(a_phys, action_t)
        loss_goal = F.mse_loss(a_goal, action_t)

        # 2. Lyapunov-INTACT Control Geometry (NO rigid isotropic Gaussian prior!)
        term_mask = is_terminal.float().unsqueeze(-1)
        term_count = torch.clamp(term_mask.sum(), min=1.0)
        loss_term = (((z_t - g) ** 2).sum(dim=-1, keepdim=True) * term_mask).sum() / term_count

        d_t = torch.norm(z_t - g, dim=-1)
        d_next = torch.norm(z_next - g, dim=-1)
        non_term = 1.0 - is_terminal.float()
        lyap_viol = F.relu(d_next - self.lyapunov_gamma * d_t) * non_term
        loss_lyap = (lyap_viol ** 2).mean()

        # 3. Per-Modality SADL Supply Guard (prevents BN-masked collapse & sparse-force dominance!)
        loss_sadl_v, m_v = self.sadl(aux_t["h_v"], aux_t["z_v"])
        loss_total = (
            0.5 * loss_phys
            + 1.0 * loss_goal
            + self.lam_term * loss_term
            + self.lam_lyap * loss_lyap
            + self.lam_sadl_vis * loss_sadl_v
        )

        logs = {
            "loss_total": float(loss_total.detach().item()),
            "loss_phys": float(loss_phys.detach().item()),
            "loss_goal": float(loss_goal.detach().item()),
            "loss_lyap": float(loss_lyap.detach().item()),
            "vis_H_var": m_v["H_var_energy"],
        }

        if self.use_force and "h_f" in aux_t:
            loss_sadl_f, m_f = self.sadl(aux_t["h_f"], aux_t["z_f"])
            loss_total = loss_total + self.lam_sadl_force * loss_sadl_f
            logs["force_H_var"] = m_f["H_var_energy"]

        return loss_total, logs

    # --------------------------------------------------------------------------
    # Inverted Sim2Real Calibration vs Traditional VLA Fine-Tuning Switches
    # --------------------------------------------------------------------------

    def set_inverted_calibration_mode(self):
        """Freeze downstream actor; ONLY calibrate upstream encoders into original Z space."""
        for p in self.actor.parameters():
            p.requires_grad = False
        for m in [self.enc_vis, self.proj_vis]:
            for p in m.parameters():
                p.requires_grad = True
        if self.use_force:
            for m in [self.enc_force, self.proj_force]:
                for p in m.parameters():
                    p.requires_grad = True

    def set_traditional_vla_finetune_mode(self):
        """Baseline: freeze upstream encoders; fine-tune downstream actor."""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.actor.parameters():
            p.requires_grad = True


# ==============================================================================
# 4. Self-Contained Smoke Test (Run on GPU or CPU with `python3 sadl_jepa_pytorch.py`)
# ==============================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EquivariantLyapunovINTACT(
        action_dim=7, z_dim=64, use_force=True, force_dim=6, equivariant_actor=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    B = 32
    rgb_t = torch.randn(B, 3, 64, 64, device=device)
    rgb_n = torch.randn(B, 3, 64, 64, device=device)
    # Simulate sparse force sensor (70% zeros!)
    force_t = torch.randn(B, 6, device=device) * (torch.rand(B, 1, device=device) > 0.7).float()
    force_n = torch.randn(B, 6, device=device) * (torch.rand(B, 1, device=device) > 0.7).float()
    act_t = torch.randn(B, 7, device=device)
    term = (torch.rand(B, device=device) > 0.9).float()
    goal = torch.randn(B, 64, device=device)  # Frozen CLIP/LLM embedding

    loss, logs = model.compute_loss(rgb_t, rgb_n, act_t, term, force_t, force_n, goal)
    opt.zero_grad()
    loss.backward()
    opt.step()
    print("[SmokeTest OK]", logs)

    # Verify Inverted Calibration switch
    model.set_inverted_calibration_mode()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[Inverted Calibration Mode] Trainable upstream params: {trainable:,} | Frozen actor params: {frozen:,}")
