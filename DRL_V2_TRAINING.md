# 逐子代 PPO 与多核训练

本次修改不涉及数据集文件、偏好分布或动态插点算法。现有 `[1.0, 0.0]`、`[0.0, 1.0]` 样本继续按原偏好训练。按照用户要求，后续验证仅使用已有解释器，不再创建环境或安装依赖，未启动完整训练。

## 下一次训练的模型

新模型默认使用 `--policy-kind child`，需要新建 checkpoint。保留 swap、inversion、relocate、separator_shift 四个算子，不增加离散动作组合，也不规定每代必须使用哪些算子或各用多少次。

每代执行过程：

1. 使用现有锦标赛父代选择和 OX 交叉，生成整批候选子代；尚未执行变异。
2. 提取 26 维种群状态、2 维偏好嵌入以及每个候选子代的 14 维特征。
3. 共享 actor 分别输出每个子代的四算子概率；各子代独立采样。
4. 在相应子代上执行对应变异，再使用原有合法性修复和 NSGA-III 环境选择。
5. 记录这一整代的全局奖励，通过 GAE 更新 actor 和 critic。

Actor 使用种群编码、偏好编码和当前子代编码；critic 使用种群编码、偏好编码及所有子代编码的均值。默认隐藏层宽度为 128。子代顺序变化会相应改变动作顺序，critic 不依赖子代排列。模型仍为 MLP，没有引入 GNN。

14 维子代特征按顺序为：总距离、路径长度方差；这两个目标与父代均值的差；这两个目标与父代逐目标最优值的差；车辆路线长度的最小值、最大值、标准差；车辆任务数的最小值、最大值、标准差；子代路线中边长的均值、最大值。父代逐目标最优值不一定来自同一个父代。所有特征均在变异前计算。

令 D 为全部初始任务点和车辆起点包围盒的对角线长度，n 为初始任务数。距离目标及差值除以 `max(D, 1e-6) * sqrt(n)`，方差目标及差值除以 `max(D, 1e-6)^2`；路线及边长除以 `max(D, 1e-6)`；任务数除以 `max(n / m, 1)`。这是固定的几何归一化，不随当前种群或偏好改变。

## 学习目标与奖励

默认 `--reward-mode preference`：

```text
scale = [max(D, 1e-6) * sqrt(n), max(D, 1e-6)^2]
cost_t = min_x preference · (objectives_t(x) / scale)
reward_t = clip(delta_HV / reference_area
                + beta * (cost_t - cost_(t+1)), -1, 1)
```

`beta` 由 `--preference-reward-weight` 控制，默认 1。`--reward-mode hv` 仅使用固定参考点的 HV 增益。`legacy_hv` 保留旧版相对 HV 奖励。

新奖励的 HV 参考点为 `1.1 * [B_distance, B_variance]`，其中：

```text
B_distance = max(n * D, 1)
B_variance = max(B_distance^2 * (m - 1) / m^2, 1)
```

参考点由实例几何确定，避免随初始种群随机变化。它是较松的上界，归一化 HV 增益可能较小；不能直接沿用旧版奖励的数值尺度解读曲线。偏好权重的意义也依赖上述明确的目标尺度。是否需要调整 beta 或熵系数，应根据目标机器上的奖励分量和策略熵判断，本次没有性能实验支持预设结论。

一代的联合动作概率是各子代所选算子概率的乘积；代码通过求和 log probability 计算联合 PPO ratio，并对联合 ratio 做 clipping。actor 和 critic 都使用全局奖励对应的 GAE。即时 operator credit 仍作为诊断信息和上一代状态特征保留，不作为 actor 的独立训练标签。采用梯度范数限制、非有限梯度检查及可配置 KL 提前停止，默认 `--target-kl 0.03`；设为 0 可关闭 KL 提前停止。熵正则按子代取均值，便于比较不同种群规模。

`--policy-kind population` 为对照配置：各子代仍分别采样，但共享同一个种群概率分布，没有子代特征。不能把此配置视为完全复现旧训练目标，因为它同样使用修正后的全局 GAE 和联合 clipping。

## 24 核并行策略

并行单位是完整的 NSGA-III episode。主进程冻结当前策略，把同一版本模型发送给持久化子进程；各进程独立完成 episode。主进程按提交顺序收集数据，统一执行一次 PPO 更新，然后开始下一批。子进程不优化参数、不写 checkpoint。

每个采样进程限制为 1 个 PyTorch/BLAS 计算线程，避免多进程再次嵌套多线程。使用 spawn，训练期间复用进程池，避免每次 update 重新启动。单个 episode 的代际依赖仍顺序执行。此实现主要加速环境采样，优化阶段仍由主进程执行。

| 参数 | 行为 |
| --- | --- |
| `--workers 0` | 自动使用 `min(episodes_per_update, max(1, 系统可见CPU数 - 2))` |
| `--workers 1` | 串行采样，作为效率对照 |
| `--workers N` | 显式指定进程数，但不超过 episodes_per_update |
| `--episodes-per-update B` | 每次 PPO 更新收集 B 个 episode；与 workers 分开配置 |

系统可见 CPU 数为 24 时，默认 B=4 对应 4 个进程；B=32 对应自动 22 个进程。已有训练使用 B=4 时，建议先保持 B=4，通过 workers=4 提速。为了占满 22 个进程而把 B 改为 24/32，会改变训练批量、总采样量及更新频率，不能作为纯并行提速比较。

采样动作使用独立 episode RNG，由模型种子和 episode 种子确定，不使用 worker 编号。相同模型、实例序列、episode 种子和批量下，串行与并行预期产生相同采样数据；相关测试会在安装有 PyTorch 的机器上检查数值一致性。跨硬件或跨数学库不承诺逐位一致。

JSON 报告记录完整 PPO 配置、`collection_seconds`、`optimization_seconds`、`rollout_steps_per_second`、`episodes_per_second`、实际 workers 和每次更新的采样步数。首批采样时间包含进程启动成本；评估持续运行效率时应观察后续批次。没有在本地测得或承诺线性加速倍数。

本地验证记录（2026-10-17）：已有解释器执行 `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -rs`，57 项通过，2 个依赖 PyTorch 的测试模块跳过；41 个 Python 文件通过 AST 和内存编译检查，`git diff --check` 通过。环境、子代特征、动作校验、全局奖励、GAE 终止边界及基线随机数顺序已执行回归检查；神经网络前向/反向、checkpoint 运行兼容性和 spawn 多进程一致性测试已经编写，但本地缺少 PyTorch，尚未执行。完整训练结果与多核加速效果需要目标机器验证。

## 目标机器执行

以下命令使用目标机器已有的 Python 环境及原数据集，不需要执行数据生成命令。数据路径若不同，请替换为实际路径。

先执行测试：

```bash
python -m pytest -q -rs
```

其中 `test_rl.py`、`test_parallel_training.py` 需要现有 PyTorch；缺少时会显式跳过，跳过不代表训练与多进程测试通过。其余环境、特征、奖励及算法回归测试可在没有 PyTorch 的环境中执行。

在原数据集上进行小规模运行检查：

```bash
python scripts/train_ppo.py \
  --dataset data/train_clustered_extremes_150x10 \
  --validation-dataset data/validation_clustered_extremes_150x10 \
  --updates 2 --episodes-per-update 2 --workers 2 \
  --generations 3 --population 8 \
  --validation-every 1 --validation-instances 2 \
  --checkpoint checkpoints/ppo_child_v2_smoke.pt --seed 42
```

正式训练起点示例；updates=100 是可修改的运行预算，不是已验证最优参数：

```bash
python scripts/train_ppo.py \
  --dataset data/train_clustered_extremes_150x10 \
  --validation-dataset data/validation_clustered_extremes_150x10 \
  --policy-kind child --reward-mode preference \
  --updates 100 --episodes-per-update 4 --workers 4 \
  --generations 240 --population 32 \
  --validation-every 10 --validation-instances 10 \
  --checkpoint checkpoints/ppo_child_v2.pt --seed 42
```

不加 `--preference` 会逐实例读取现有偏好，不改写 JSON。验证复用采样池，以固定 episode 种子采样，不更新参数；以平均累计奖励保存 `ppo_child_v2.best.pt`。

纯效率比较：保持同一数据、种子、updates、population、generations、episodes-per-update、奖励配置及熵调度，只把 workers 从 1 改为 4，使用不同 checkpoint/metrics 路径。比较采样耗时与总耗时，并检查最终模型/奖励是否一致。

## 评估与兼容性

独立评估和已有批量并行评估都支持新 checkpoint。新模型默认按固定 episode 种子逐子代采样，与训练的动作机制一致；`evaluate_ppo.py --deterministic-policy` 可改为每个子代 argmax，不保证每代包含全部算子。固定种子采样可复现，但不等于策略 argmax。

```bash
python scripts/evaluate_ppo.py \
  --dataset data/test_150x10_compatible \
  --checkpoint checkpoints/ppo_child_v2.best.pt \
  --generations 240 --population 32 --seed 42 \
  --metrics results/ppo_child_v2.eval.json
```

新奖励模式下，从 Pareto 前沿按固定几何尺度的加权目标选择最终初始路线，与奖励一致。旧 checkpoint 保留原网络、原 HV 奖励及原算子配额评估规则，最终解仍使用原前沿 min-max 归一化规则。baseline 同样保留原选择规则。报告记录 `policy_kind`、`reward_mode`、`action_selection`、`solution_selection`，以及逐实例 `hv_reference` 和新环境的 `objective_scale`。

**比较限制：** 新模型与旧 checkpoint/baseline 的原始 `final_hv` 使用不同参考点，不能直接比较其大小；新模式与原模式的中间偏好最终解选择尺度也不同。端到端结果中的总距离、方差仍是相同物理目标，可按同实例同偏好报告；若研究结论需要将差异归因于子代策略，应在统一奖励/选择尺度下比较 child 与 population，并在后续实验中统一 HV 参考点。

checkpoint 原子替换保存模型、优化器、模型类型、维度、特征名称、配置和模型种子。新 child 网络不能直接由旧网络扩展恢复，应重新训练。`--resume` 保留所加载模型的架构与优化器，但不恢复数据采样器位置、update 编号或熵调度进度，属于参数续训，不是逐步完全一致的中断恢复。新脚本恢复旧模型后也会使用全局 GAE/联合 clipping，无法精确复现旧版训练轨迹。

本次 PPO 仍只优化初始静态任务，动态事件继续由原有执行器在初始路线生成后处理。
