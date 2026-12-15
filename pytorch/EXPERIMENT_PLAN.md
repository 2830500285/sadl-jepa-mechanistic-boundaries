# 基于 SADL 2.0 + Equivariant Lyapunov-INTACT 的正式实验与消融方案

本方案对应两条在沙盒受控实验（含 16×16×3 真实像素闭环验证）中已跑出强信号的独立研究主线，可直接迁移至 PyTorch + GPU 平台冲击 **CoRL / NeurIPS / ICML**。

---

## 研究主线一：强接触与遮挡操作下的多模态防吞噬（Per-Modality SADL）

### 核心科学问题
在插孔、拧螺丝、装配等强接触具身任务中，RGB 视觉在靠近接触面时易被夹爪严重遮挡，而触觉/力觉信号在自由空间（60%–80% 帧）高度稀疏为零。直接将两路特征送入带 BatchNorm 的 JEPA 投影层时，强偏置与视觉主导会导致稀疏力觉编码器发生隐蔽表征坍塌（差异能量归零）。

### 推荐标准基准
1. **TacSL / IsaacGym Peg-in-Hole & Bolt-Nut Assembly**（带真实 RGB + 6-DoF 力矩/GelSight 触觉 + 夹爪遮挡）
2. **Robosuite Door / NutAssembly**（视觉遮挡 + 末端力传感器）

### 强基线与消融矩阵

| 组别 | 模态输入 | 坍塌防线 | 核心验证目标 |
| :--- | :--- | :--- | :--- |
| Baseline 1 | RGB-Only | INTACT + SADL 1.0 | 确立纯视觉在遮挡/强接触下的性能下界 |
| Baseline 2 | RGB + Force | Diffusion Policy / ACT | 强生成式策略基线对比（含推理延迟对比） |
| Baseline 3 | RGB + Force | LeWM / INTACT（仅输出端 VICReg） | 复现稀疏力觉编码器内部差异能量坍塌（Modality Dominance） |
| Ablation A | RGB + Force | 融合后整体加 SADL（Joint SADL） | 验证仅对融合后 $Z$ 加供需约束能否救活弱模态 |
| **Ours** | **RGB + Force** | **按模态独立加 SADL（Per-Modality SADL）** | 验证独立护航视觉 $H_v$ 与稀疏力觉 $H_f$ 带来的插入成功率跃升 |

### 必报核心指标
- 插入成功率（Success Rate, 3–5 seeds × 100 episodes）与卡死率（Jamming Rate）
- 力觉编码器 $H_f$ 样本差异能量占比（Var-Energy %）与有效秩（Effective Rank）
- 闭环推理延迟（ms / step，对比 Diffusion Policy 与 CEM 搜索）

---

## 研究主线二：平移等变 Lyapunov-INTACT 与倒置 Sim2Real 校准

### 核心科学问题
1. **零样本组合语言转向**：纯 INTACT 从零学语言目标吸引子 $g$ 无法涌现组合泛化；仅冻结预训练 LLM/CLIP 目标嵌入 $g$ 仍会被非线性 MLP 动作算子破坏组合平移等变性。将动作算子约束为相对差值等变 $A(g - z_t)$ 并配合去高斯 Lyapunov 收缩，可使未见组合指令的零样本成功率跃升。
2. **倒置 Sim2Real 校准**：在少样本真机视觉域偏移（光照/视角变化）下，传统 VLA“冻上游、调下游”会过拟合破坏原本的组合与 OOD 泛化；“冻下游、只校准上游编码器回原 $Z$ 坐标系”可同时保住 ID 与 Zero-Shot OOD 泛化。

### 推荐标准基准
1. **LIBERO-Spatial / LIBERO-Goal**（测试组合语言指令留一零样本 + 中途改口 Language Steering）
2. **RoboTwin Clean2Random**（测试少样本仿真到随机扰动/域偏移迁移，防背答案硬榜单）
3. **PushT / Meta-World Reach-Push-Pick**（测试半空动态扰动 OOD 追空与隐空间 $\|z_t - g\|$ 单调收缩相关性）

### 强基线与消融矩阵

| 消融维度 | 对比配置 | 预期现象与验证指标 |
| :--- | :--- | :--- |
| **隐空间先验** | 硬高斯（SIGReg / SADL 1.0） vs. 去高斯 Lyapunov 收缩（SADL 2.0） | 对比 ID/OOD 成功率与 $\|z_t - g\|$ 对真实 cost-to-goal 的 Pearson 相关系数 $r$ |
| **语言先验与算子等变性** | ① 从零学 $E_L$ ② 冻 LLM + 4-slot MLP ③ **冻 LLM + 等变 $A(g - z_t)$** | 留一组合指令零样本成功率（Zero-Shot）与中途改口转向成功率（Mid-Flight Steering） |
| **微调范式** | ① Zero-Shot 不微调 ② 冻上游调下游（VLA） ③ **冻下游校准上游（倒置）** | 仅用 5–10 条目标域（已见指令）轨迹微调后，测目标域 **未见组合指令（Real Zero-Shot）** 成功率 |
| **外部强基线** | Diffusion Policy / ACT / V-JEPA 2 + CEM / OpenVLA 微调 | 公平对比数据效率（轨迹条数）、模型参数量（18M 级 vs 7B）与推理速度 |

---

## GPU 启动检查清单
1. 直接复用同目录的 `sadl_jepa_pytorch.py`：
   - 224×224 真实图像时，将 `RGBSpatialEncoder` 中的 3 层 Conv 替换为预训练或随机初始化的 `ResNet-18`（去掉全局平均池化，接 `SpatialSoftmax`）。
   - 多任务语言指令时，将 `goal_emb` 接入冻结的 CLIP Text Encoder 或 Sentence-BERT 线性投影层。
2. 训练阶段调用 `model.compute_loss(...)`；Sim2Real 校准阶段调用 `model.set_inverted_calibration_mode()`，仅用目标域 5–10 条轨迹做 200–500 step 轻量校准。
