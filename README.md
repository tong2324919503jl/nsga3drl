# NSGA-III + DRL 动态加点 Open MTSP MVP

本仓库当前实现范围：

- 开放型双目标 MTSP（总距离、车辆路径长度方差）；
- 分隔符整数编码、合法性修复、交叉/变异/2-opt；
- 自包含的 NSGA-III 风格参考方向环境选择；
- 合成静态/动态数据集生成器；
- 两种可选的动态插点和剩余路径重规划策略；
- 逐子代特征与偏好条件 MLP、全局 GAE / 联合动作 PPO 算子选择；
- 持久化多进程采样与主进程统一更新，支持多核训练。

未包含：GAT、交叉注意力、PPO 父代选择、真实路网距离。

本次逐子代 PPO 与 24 核训练的设计、运行命令、兼容性和检查边界见 [DRL_V2_TRAINING.md](DRL_V2_TRAINING.md)。新训练默认使用 child 模型；数据集及其偏好不变。

数据集字段、动态事件与 `arrival_completed_tasks` 的精确定义见 [DATASET_FORMAT.md](DATASET_FORMAT.md)。

## Conda 环境安装

环境定义位于 `environment.yml`，固定使用 Python 3.11.9、NumPy 1.26.4、SciPy 1.11.4、PyTorch 2.2.2、pytest 8.2.2、pip 24.2 和 setuptools 70.3.0。CPU 环境在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate nsga3drl
```

`environment.yml` 的 PyTorch 包默认由 Conda 根据目标平台解析。若目标机器具备 NVIDIA GPU，并且需要指定 CUDA 运行时，请创建环境后安装与驱动兼容的 PyTorch CUDA 元包。例如 CUDA 11.8：

```bash
conda activate nsga3drl
conda install pytorch-cuda=11.8 -c pytorch -c nvidia
```

不要同时使用 `pip install torch` 或升级 NumPy/SciPy/PyTorch；这会破坏该锁定组合。若要完全按已有环境文件重建，可先执行 `conda env remove -n nsga3drl`，然后再次执行 `conda env create -f environment.yml`。

首次在目标平台成功创建环境后，执行以下命令可导出包含**全部直接与间接 Conda 包、精确构建号和下载地址**的同平台锁定文件：

```bash
conda activate nsga3drl
conda list --explicit > conda-explicit-linux-64.txt
```

后续在相同操作系统/CPU 架构的平台上可不经求解器重建为完全一致的环境：

```bash
conda create -n nsga3drl-repro --file conda-explicit-linux-64.txt
conda activate nsga3drl-repro
```

如果目标平台不是 Linux x86_64，请把导出文件名改为相应平台名，并在该平台上重新导出；Conda 二进制包不能跨平台复用。

## 验证与示例

```bash
pytest
python scripts/run_baseline.py --tasks 30 --vehicles 3 --generations 80
python scripts/generate_dataset.py --output data/demo --instances 30 --tasks 150 --vehicles 10 --dynamic-rate 0.1
python scripts/train_ppo.py --updates 10 --episodes-per-update 4
```

训练 PPO 时，使用 `balanced5` 使偏好 `[0.1,0.9]`、`[0.3,0.7]`、`[0.5,0.5]`、`[0.7,0.3]`、`[0.9,0.1]` 在实例中均衡出现；偏好向量会作为 PPO 状态输入。固定单一偏好可使用 `--preference-mode fixed --preference 0.7 0.3`。

```bash
python scripts/generate_dataset.py --output data/train_150x10 --instances 50 --tasks 150 --vehicles 10 --distribution clustered --dynamic-rate 0.1 --preference-mode balanced5 --seed 20260801
python scripts/generate_dataset.py --output data/test_150x10_preferences --instances 30 --tasks 150 --vehicles 10 --distribution clustered --dynamic-rate 0.1 --preference-mode balanced5 --seed 31415
```

`--distribution mixed` cycles through uniform, clustered and hotspot distributions. With `--paired-preferences --preference-mode balanced5`, `--instances` means the number of base spatial scenarios; each base scenario is emitted five times with identical coordinates/events and different preferences. PPO training defaults to `--sampling epoch`, which visits every instance once before reshuffling.

数据集可以不保存偏好，由运行命令提供：

```bash
python scripts/generate_dataset.py --output data/test_no_preference --instances 20 --tasks 150 --vehicles 10 --distribution mixed --dynamic-rate 0.1 --omit-preference --seed 31415
python scripts/evaluate_ppo.py --dataset data/test_no_preference --checkpoint checkpoints/ppo_ideal_150x10.best.pt --preference 0.5 0.5 --generations 160 --population 32
```

使用已生成数据集而非临时随机实例：

```bash
python scripts/run_baseline.py --instance data/demo/clustered_v10_n150_123456.json --population 64 --generations 50 --seed 42
python scripts/train_ppo.py --dataset data/demo --updates 10 --episodes-per-update 4 --generations 20 --seed 42
python scripts/evaluate_ppo.py --dataset data/test --checkpoint checkpoints/ppo_child_v2.pt --generations 20
```

NSGA-III/PPO 只优化初始任务；车辆执行初始计划时每完成 10 个任务才触发一次动态插点，动态阶段不再运行 NSGA-III/PPO。

基线为“静态初始 NSGA-III + 随机变异算子选择”，随后使用同一动态执行器；默认采用 `tsp_scored` 逐车 TSP 打分，也可选择 `greedy_score_then_tsp`。动态执行阶段不再调用 NSGA-III 或 PPO。

`run_baseline.py` 和 `evaluate_ppo.py` 输出的 `preferred_solution.total_distance`、`variance` 是动态执行完成后的真实路线目标；`initial_total_distance`、`initial_variance` 是初始 150 点方案的目标。数据集没有偏好字段时，必须通过 `--preference EFFICIENCY FAIRNESS` 提供权重；若数据集有偏好字段，则默认逐实例读取，也可以用命令行覆盖。

训练每次 update 后都会覆盖保存 checkpoint，并写入 `<checkpoint>.train.json`；评估会写入 `<checkpoint>.eval.json`。终端中的 `elapsed` 是已完成部分的准确耗时，`projected_total` 是按当前平均速度预测的整轮总耗时。训练支持从 checkpoint 继续：

```bash
python scripts/train_ppo.py --dataset data/demo --resume checkpoints/ppo_operator_selector.pt --checkpoint checkpoints/ppo_operator_selector.pt --updates 10
```

训练可通过独立验证集选择累计奖励最高的最佳 checkpoint：

```bash
python scripts/train_ppo.py --dataset data/train --validation-dataset data/validation --validation-every 10 --validation-instances 10 --checkpoint checkpoints/ppo.pt
```

最佳模型会写入 `checkpoints/ppo.best.pt`；最终测试应加载该文件，而不是默认的最后一次 update 模型。

评估不计算梯度、不更新参数。新模型默认按固定 episode 种子逐子代采样；独立评估增加 `--deterministic-policy` 可改用逐子代 argmax。旧 checkpoint 仍使用原确定性算子配额规则。新旧 HV 参考点及最终解归一化规则的差异见训练说明，原始 HV 不可跨规则直接比较。

训练通过 `--workers` 控制采样进程数，默认自动取 `min(episodes-per-update, CPU数 - 2)`，至少 1。24 核机器配合默认 `--episodes-per-update 4` 使用 4 个采样进程，不会为了占满核心自动改变 PPO 批量。仅比较并行效率时保持批量不变，对比 `--workers 1` 与 `--workers 4`。

所有脚本接受 `--seed`，便于复现。

## 并行、可续跑的批量评估

`scripts/run_parallel_evaluation.py` 可将不同实例、偏好、PPO checkpoint 版本和动态策略拆成独立任务，在多个 CPU 进程中并行评估。每完成一个任务就提交到 SQLite 状态库；中断后重复执行相同命令，会跳过已完成任务。改变数据集、checkpoint、偏好或算法参数时需要使用新的 `--state-db`，否则脚本会拒绝混用不同配置的结果。

```bash
python scripts/run_parallel_evaluation.py \
  --dataset data/test_150x10_compatible \
  --checkpoint ppo1h=checkpoints/ppo_constructive_ls_g240_1h.best.pt \
  --method ppo --method baseline \
  --dynamic-strategy greedy_score_then_tsp \
  --dynamic-strategy tsp_scored \
  --preference 1.0 0.0 --preference 0.8 0.2 --preference 0.6 0.4 \
  --preference 0.5 0.5 --preference 0.4 0.6 --preference 0.2 0.8 \
  --preference 0.0 1.0 \
  --generations 240 --population 32 --seed 42 --workers 8 \
  --output-dir results/preference_comparison \
  --state-db results/preference_comparison/resume.sqlite3
```

`--checkpoint LABEL=PATH` 和 `--method` 可重复提供，以并行比较多个模型版本与 baseline；偏好和动态策略也支持重复提供。每个组合写出独立的兼容评估 JSON，SQLite 数据库是断点续跑的权威记录。按 `Ctrl+C` 会在当前运行任务完成后保存进度；重新执行原命令即可续跑。

### 消融方法：no_evolution

`--method no_evolution` 是"无进化环"消融对照：静态阶段只保留初始解构造（4.2 节）与按权重的最终选解（4.5 节），不运行 NSGA-III 进化，也不需要 checkpoint。它与 baseline 共享同一种子、种群规模与偏好，因此**初始种群与 baseline 的第 0 代逐位相同**，两方法的唯一差别就是进化环（含 DRL 算子选择）；输出 JSON 与现有评估格式兼容，其中 `evolution_generations` 为 0，`policy_kind` 为 `no_evolution`。

```bash
python scripts/run_parallel_evaluation.py \
  --dataset data/test_150x10_compatible \
  --method baseline --method no_evolution \
  --dynamic-strategy greedy_score_then_tsp --dynamic-strategy tsp_scored \
  --preference 1.0 0.0 --preference 0.8 0.2 --preference 0.6 0.4 \
  --preference 0.5 0.5 --preference 0.4 0.6 --preference 0.2 0.8 \
  --preference 0.0 1.0 \
  --generations 240 --population 32 --seed 42 --workers 22 \
  --output-dir results/ablation_no_evolution \
  --state-db results/ablation_no_evolution/resume.sqlite3
```

该批共 2 方法 × 2 动态策略 × 7 权重 × 20 实例 = 560 个任务；与 `results/preference_comparison` 中同参数的 baseline/PPO 结果对比，即可量化"去掉进化环后初始构造 + 加权选解 alone"的解质量与耗时。

### 消融方法：baseline_random_init

`--method baseline_random_init` 是"随机初始解"消融对照：NSGA-III 进化环完整保留（同代数、同种群规模、同种子、随机算子选择），只把初始种群从构造式启发式 + 局部搜索换成**纯随机合法种群**。与 `baseline` 的唯一差别就是初始解构造，用于量化 4.2 节初始解构造对最终解质量的贡献。

```bash
python scripts/run_parallel_evaluation.py \
  --dataset data/test_150x10_compatible \
  --method baseline --method baseline_random_init \
  --dynamic-strategy greedy_score_then_tsp --dynamic-strategy tsp_scored \
  --preference 1.0 0.0 --preference 0.8 0.2 --preference 0.6 0.4 \
  --preference 0.5 0.5 --preference 0.4 0.6 --preference 0.2 0.8 \
  --preference 0.0 1.0 \
  --generations 240 --population 32 --seed 42 --workers 22 \
  --output-dir results/ablation_random_init \
  --state-db results/ablation_random_init/resume.sqlite3
```

输出中 `policy_kind` 为 `random_initial_population`，JSON 格式与现有评估一致。与 `baseline`（构造式初始解）对比可得初始解构造的净贡献；与 `no_evolution`（构造式初始解 + 无进化）对比可区分"初始解质量"与"进化环"两条贡献路径。
python scripts/run_baseline.py \
    --dataset data/test_150x10_compatible \
    --preference 1.0 0.0 \
    --population 32 \
    --generations 160 \
    --seed 42 \
    --metrics results/baseline_150x10.eval.json \
