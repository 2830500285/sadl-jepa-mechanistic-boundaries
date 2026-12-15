# On the Mechanistic Boundaries of Decoder-Free Multimodal JEPA

**Supply-Demand Collapse, Tangent-Bundle Grounding, and Multi-Slot Factorization**  
*无解码器多模态 JEPA 的机理边界研究：供需防坍塌、物理切空间对齐与四槽位解耦分解*

**Author:** Fenglin Gong  
**Affiliation:** College of Transportation, Shandong University of Science and Technology, Qingdao, China  
**Paper:** [English PDF](paper/SADL_JEPA_Mechanistic_Boundaries_Fenglin_Gong.pdf) | [中文版 PDF](paper/SADL_JEPA_Mechanistic_Boundaries_Fenglin_Gong_ZH.pdf) | [Overleaf LaTeX Sources](paper/latex/)

## Overview

This repository provides the complete, 100% reproducible pure-NumPy mechanistic verification suite (Exp 1–9), supplementary stress tests, GPU-ready PyTorch reference implementation, and LaTeX paper sources investigating the exact strengths and failure boundaries of decoder-free multimodal Joint-Embedding Predictive Architectures (JEPA).

### Key Empirical Findings

| Experiment / Mechanism | Main Finding | Verified Metric (3 Seeds) |
| :--- | :--- | :--- |
| **Exp 2: BN Null-Space & Lyapunov Basin** | Exact BN shared-mean gradient truncation repaired by SADL; global OOD Lyapunov funnel | BN null grad `6.92e-16` vs SADL `0.003`; OOD Basin **`100.0%`** vs Gaussian `63.8%` |
| **Exp 3: Force Sparsity × $\lambda_S$ Phase Diagram** | Tuning-free anti-collapse plateau across 4 orders of magnitude of $\lambda_S$ | **`88.4%–99.8%`** var-energy up to `90%` sparsity (`89.3%` at `95%` sparsity) |
| **Exp 1 & 5: 2-Link Arm Reacher (Boundary 1)** | Direct INTACT is `16–19×` faster than CEM, but unnormalized Lyapunov degrades on periodic multi-solution kinematics | INTACT 1.0 **`44.4%`** (`0.024 ms`) vs Lyapunov 2.1 `23.3%` (`0.020 ms`) vs CEM `25.6%` (`0.385 ms`) |
| **Exp 7: Recursive Sim2Real (Boundary 3)** | Inverted upstream calibration dominates on appearance/bias drift with 25 transitions, but drops on $35^\circ$ rotation | R1 Bias: **`95.8%`** vs FT `77.5%`; R2 Rotation: `47.5%` vs FT **`81.7%`** |
| **Exp 8: Symmetric Tangent-Bundle Grounding** | Symmetric tangent gradients ($+z_{t+1}, -z_t$) unlock zero-shot counterfactual T-0 reversal; asymmetric stop-grad collapses to `0%` | Overall T-0 Reversal **`70.6%`** (`97.8%` Push/Pull, `92.2%` Left/Right); Tangent CKA `24.5 → 46.2` |
| **Exp 9: 4-Slot Decoupled Factorization** | Decoupling shared & private trunks allows 100% decoder-free InfoNCE+CKA to match a hybrid decoder | Shared Physics $R^2$ **`0.797`**, Modality-Unique $R^2$ **`0.546`** (vs Hybrid Decoder `0.792 / 0.546`) |

## Main Figures

![Core Mechanistic Diagnostics](figures/fig1_core_diagnostics.png)
![Boundary Stress Tests](figures/fig2_boundary_stress.png)
![Tangent Grounding and 4-Slot Decoupling](figures/fig3_tangent_4slot.png)

## Quick Start (CPU Only, ~65 Seconds)

```bash
pip install -r requirements.txt
python experiments/run_all.py
```

Or run individual experiment suites:

```bash
python experiments/run_four_cpu_experiments.py      # Exp 1-4 (BN null-space, OOD basin, 2D sparsity phase diagram)
python experiments/run_remaining_cpu_experiments.py # Exp 5-7 (Boundary 1/2/3 stress tests & recursive Sim2Real)
python experiments/run_platonic_tangent_slots.py    # Exp 8-9 (Symmetric Tangent-CKA & 4-Slot decoupling)
python experiments/run_rgb_pixel_benchmark.py       # Real 16x16x3 RGB pixel benchmark
```

## Repository Structure

```text
sadl-jepa-mechanistic-boundaries/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── experiments/                    # Pure-NumPy CPU reproducible scripts (no GPU required)
│   ├── run_all.py                  # Master runner for Exp 1-9
│   ├── run_four_cpu_experiments.py
│   ├── run_remaining_cpu_experiments.py
│   ├── run_platonic_tangent_slots.py
│   ├── run_rgb_pixel_benchmark.py
│   ├── verify_sadl.py
│   ├── verify_solve_jepa.py
│   ├── verify_frontier_jepa.py
│   └── verify_two_hard_problems.py
├── pytorch/                        # GPU-ready PyTorch implementation & scaling plan
│   ├── sadl_jepa_pytorch.py
│   └── EXPERIMENT_PLAN.md
├── figures/                        # All generated benchmark & paper figures
└── paper/                          # Compiled English & Chinese PDFs + Overleaf LaTeX sources
    ├── SADL_JEPA_Mechanistic_Boundaries_Fenglin_Gong.pdf
    ├── SADL_JEPA_Mechanistic_Boundaries_Fenglin_Gong_ZH.pdf
    └── latex/
        ├── main_en.tex
        ├── main_zh.tex
        └── fig1..3.png
```

## Citation

```bibtex
@article{gong2026mechanistic,
  title   = {On the Mechanistic Boundaries of Decoder-Free Multimodal JEPA: Supply-Demand Collapse, Tangent-Bundle Grounding, and Multi-Slot Factorization},
  author  = {Gong, Fenglin},
  journal = {Preprint, College of Transportation, Shandong University of Science and Technology},
  year    = {2026}
}
```
