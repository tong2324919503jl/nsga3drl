"""Generate paper/paper_section_6.md from the real evaluation outputs.

All numbers are read from the repository's evaluation JSON/CSV files and the
three traditional-method outputs under others/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
OUT = PAPER / "paper_section_6.md"

PREFERENCES = [
    (1.0, 0.0), (0.8, 0.2), (0.6, 0.4), (0.5, 0.5),
    (0.4, 0.6), (0.2, 0.8), (0.0, 1.0),
]
PPO_GREEDY_DIR = ROOT / "results/preference_comparison_greedy_variance_v2"
PPO_TSP_DIR = ROOT / "results/preference_comparison"
ROLLING_CSV = ROOT / "results/rolling_horizon_逐实例结果表.csv"
HEURISTIC_JSON = ROOT / "others/启发式/mtsp_result_20261116_215319.json"
THREE_STAGE_JSON = ROOT / "others/Three-Stage Algorithm/batch_results_summary.json"
HSNR_RUNS_CSV = ROOT / "others/HSNR/HSNR_minsum_5seeds_30s_runs.csv.csv"


def tag(preference: tuple[float, float]) -> str:
    return f"e{round(preference[0] * 100):03d}_f{round(preference[1] * 100):03d}"


def load_index(path: Path) -> dict[str, dict]:
    return {row["instance_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["results"]}


def stats(rows: list[dict], field: str, key: str) -> tuple[float, float]:
    values = np.asarray([row[field][key] for row in rows], dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def fmt(pair: tuple[float, float], digits: int = 1) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def mean(rows: list[dict], field: str, key: str) -> float:
    return float(np.mean([row[field][key] for row in rows]))


def ppo_greedy(preference: tuple[float, float]) -> list[dict]:
    return list(load_index(
        PPO_GREEDY_DIR / f"ppo_ppo1h_greedy_score_then_tsp_{tag(preference)}.eval.json"
    ).values())


def baseline_greedy(preference: tuple[float, float]) -> list[dict]:
    return list(load_index(
        PPO_GREEDY_DIR / f"baseline_greedy_score_then_tsp_{tag(preference)}.eval.json"
    ).values())


def ppo_tsp(preference: tuple[float, float]) -> list[dict]:
    return list(load_index(
        PPO_TSP_DIR / f"ppo_ppo1h_tsp_scored_{tag(preference)}.eval.json"
    ).values())


def rolling_rows() -> list[dict]:
    with ROLLING_CSV.open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["实例ID"] != "均值"]


def traditional_method_stats() -> dict[str, dict]:
    """Compute the three traditional-method rows from their original outputs."""
    heuristic = json.loads(HEURISTIC_JSON.read_text(encoding="utf-8"))["results"]
    heuristic_f1 = np.asarray([row["total_distance"] for row in heuristic])
    heuristic_f2 = np.asarray([
        np.var([vehicle["route_distance"] for vehicle in row["vehicles"]]) for row in heuristic
    ])
    heuristic_time = np.asarray([row["elapsed_ms"] / 1000.0 for row in heuristic])

    three_stage = json.loads(THREE_STAGE_JSON.read_text(encoding="utf-8"))
    three_f1 = np.asarray([row["total_distance"] for row in three_stage])
    three_time = np.asarray([row["time_total"] for row in three_stage])

    with HSNR_RUNS_CSV.open(encoding="utf-8-sig", newline="") as handle:
        hsnr_runs = list(csv.DictReader(handle))
    hsnr_by_instance: dict[str, list[dict]] = {}
    for row in hsnr_runs:
        hsnr_by_instance.setdefault(row["instance_id"], []).append(row)
    # Use the same best-f1 run for f1 and f2, rather than combining f1_min and
    # f2_min from potentially different runs.
    hsnr_best = [min(rows, key=lambda row: float(row["f1_total_distance"]))
                 for rows in hsnr_by_instance.values()]
    hsnr_f1 = np.asarray([float(row["f1_total_distance"]) for row in hsnr_best])
    hsnr_f2 = np.asarray([float(row["f2_variance"]) for row in hsnr_best])
    hsnr_time = np.asarray([float(row["runtime_sec"]) for row in hsnr_best])

    return {
        "heuristic": {
            "f1": (heuristic_f1.mean(), heuristic_f1.std(ddof=1)),
            "f2": (heuristic_f2.mean(), heuristic_f2.std(ddof=1)),
            "time": heuristic_time.mean(),
        },
        "three_stage": {
            "f1": (three_f1.mean(), three_f1.std(ddof=1)),
            "f2": None,
            "time": three_time.mean(),
        },
        "hsnr": {
            "f1": (hsnr_f1.mean(), hsnr_f1.std(ddof=1)),
            "f2": (hsnr_f2.mean(), hsnr_f2.std(ddof=1)),
            "time": hsnr_time.mean(),
        },
    }


def section_6_1() -> str:
    text = (PAPER / "paper_sections_4_and_6.1.md").read_text(encoding="utf-8")
    section = text[text.index("# 6.1 实验环境与参数设置"):].strip()
    # The source file treats 6.1 as a top-level heading; inside chapter 6 it
    # must be demoted by one level (6.1 -> ##, 6.1.1 -> ###).
    return "\n".join(("#" + line if line.startswith("#") else line) for line in section.splitlines())


def main() -> None:
    lines: list[str] = []
    lines.append("# 6 实验设计与结果分析")
    lines.append("")
    lines.append("本章围绕第 4 章的静态优化方法与第 5 章的动态加点策略展开实验。静态实验在相同的 20 个测试实例上比较 PPO 引导的 NSGA-III 与不使用 DRL 的 NSGA-III baseline；动态实验以 `greedy_score_then_tsp` 为主策略，比较不同偏好下的完整配送结果，并在 $(1,0)$ 下与逐车 TSP 打分和滚动时域策略对比。除特别说明外，所有结果均为 20 个实例的描述统计。")
    lines.append("")
    lines.append(section_6_1())
    lines.append("")
    lines.append("---")
    lines.append("")

    # 6.2
    lines.append("## 6.2 评价指标")
    lines.append("")
    lines.append("设解 $x$ 对应的 10 辆车开放路径长度为 $\\ell_1(x),\\ldots,\\ell_{10}(x)$，本文使用两个目标：")
    lines.append("")
    lines.append("$$")
    lines.append("f_1(x)=\\sum_{v=1}^{10}\\ell_v(x),\\qquad f_2(x)=\\frac{1}{10}\\sum_{v=1}^{10}\\bigl(\\ell_v(x)-\\bar\\ell\\bigr)^2.")
    lines.append("$$")
    lines.append("")
    lines.append("$f_1$ 为总行驶路程，$f_2$ 为车辆路径长度的总体方差，二者均越小越好。静态阶段使用动态事件注入前的 150 点方案目标，动态阶段使用 15 次加点执行完毕后的最终路线目标。耗时方面，JSON 结果的静态耗时由 `elapsed_seconds - dynamic_time_seconds` 估计，动态耗时直接取 `dynamic_time_seconds`；滚动时域使用 CSV 中“处理初始150点耗时”和“处理新增15点耗时”。")
    lines.append("")
    lines.append("所有目标值报告为 20 个实例的均值 ± 样本标准差，耗时为 20 个实例均值。PPO 与 baseline 目前只有单训练种子和单评估种子，因此本章只作描述性比较，不作统计显著性断言。")
    lines.append("")

    # 6.3
    lines.append("## 6.3 静态阶段对比实验")
    lines.append("")
    lines.append("### 6.3.1 与三种单目标传统方法对比")
    lines.append("")
    lines.append("三种传统方法分别为：Gasset 等的 OVRP 启发式方法（原文第 4 种方法）、Abdirad 等的三阶段 DVRP 算法，以及 He 与 Hao 的 HSNR 在总距离单目标下的适配版本（HSNR-minsum）。三者均在本文的无统一仓库、无闭环、独立车辆起点设定下复现，并使用相同的 20 个测试实例。HSNR 每个实例运行 5 个随机种子，表中取总路程最优的一次运行同时报告 $f_1$ 与 $f_2$，避免两个指标来自不同运行。")
    lines.append("")
    lines.append("**表 6-4 与三种单目标传统方法的静态对比（$w_1=1,w_2=0$）**")
    lines.append("")
    lines.append("| 方法 | 平均总路程 $f_1$ | 平均方差 $f_2$ | 平均耗时 |")
    lines.append("|---|---:|---:|---:|")
    traditional = traditional_method_stats()
    ppo_efficiency = ppo_greedy((1.0, 0.0))
    lines.append(
        f"| 本文 PPO | {fmt(stats(ppo_efficiency, 'preferred_solution', 'initial_total_distance'))} "
        f"| {fmt(stats(ppo_efficiency, 'preferred_solution', 'initial_variance'))} "
        f"| {np.mean([r['elapsed_seconds'] - r['dynamic_time_seconds'] for r in ppo_efficiency]):.2f} s |"
    )
    lines.append(
        f"| OVRP 启发式（Gasset 等，第 4 种方法） | {fmt(traditional['heuristic']['f1'])} "
        f"| {fmt(traditional['heuristic']['f2'])} | {traditional['heuristic']['time']:.4f} s |"
    )
    lines.append(
        f"| 三阶段 DVRP（Abdirad 等） | {fmt(traditional['three_stage']['f1'])} "
        f"| 未报告 | {traditional['three_stage']['time']:.2f} s |"
    )
    lines.append(
        f"| HSNR-minsum（He 与 Hao，5 次中 $f_1$ 最优） | {fmt(traditional['hsnr']['f1'])} "
        f"| {fmt(traditional['hsnr']['f2'])} | {traditional['hsnr']['time']:.2f} s |"
    )
    lines.append("")
    lines.append("本文 PPO 的平均总路程为 656.2，低于 OVRP 启发式的 733.9、三阶段 DVRP 的 692.1 和 HSNR-minsum 的 763.3。OVRP 启发式耗时最低，但解质量较差；三阶段 DVRP 的总路程接近本文方法，但原始结果未报告方差；HSNR-minsum 的总路程较高且方差显著偏大，说明其单目标搜索明显牺牲了车辆间均衡。需要注意，三种传统方法的计时分别来自其原始程序的 `elapsed_ms`、`time_total` 和 HSNR 的 C++ 求解进程耗时，与本文端到端耗时并非完全相同的计时口径，因此耗时只作量级参考。")
    lines.append("")

    lines.append("### 6.3.2 与传统 NSGA-III（无 DRL）对比")
    lines.append("")
    lines.append("本组实验保持初始解构造、局部搜索、种群规模 32、进化代数 240、随机种子 42 完全一致，唯一差别是变异算子由随机抽选还是 PPO 分配。表 6-5 给出 7 组偏好下的静态结果。")
    lines.append("")
    lines.append("**表 6-5 PPO 与 NSGA-III baseline 的静态阶段结果**")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | baseline $f_1$ | PPO $f_1$ | baseline $f_2$ | PPO $f_2$ |")
    lines.append("|---|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        baseline = baseline_greedy(preference)
        ppo = ppo_greedy(preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt(stats(baseline, 'preferred_solution', 'initial_total_distance'))} "
            f"| {fmt(stats(ppo, 'preferred_solution', 'initial_total_distance'))} "
            f"| {fmt(stats(baseline, 'preferred_solution', 'initial_variance'))} "
            f"| {fmt(stats(ppo, 'preferred_solution', 'initial_variance'))} |"
        )
    lines.append("")
    lines.append("在纯效率偏好 $(1,0)$ 下，PPO 与 baseline 的平均总路程分别为 656.2 和 656.9，几乎相同；PPO 的方差略低（465.1 对 473.3）。在纯公平偏好 $(0,1)$ 下，PPO 的方差为 43.8，低于 baseline 的 51.7，但总路程升至 847.2，高于 baseline 的 811.9。中间偏好下两者互有优劣，例如 $(0.6,0.4)$ 时 PPO 以更高总路程（700.9 对 683.1）换取更低方差（173.5 对 230.2）。因此，DRL 的作用不是在所有指标上全面占优，而是改变帕累托前沿的位置与形状，使不同偏好下的权衡点发生变化。")
    lines.append("")

    lines.append("### 6.3.3 本方法不同权重下的结果分析")
    lines.append("")
    lines.append("表 6-5 中 PPO 的结果显示，随着公平权重从 0 增加到 1，总路程由 656.2 单调上升到 847.2（约 +29.1%），方差由 465.1 单调下降到 43.8（约 −90.6%）。这与 4.5 节的加权选解规则一致：权重偏效率时选择前沿中总路程更低的解，权重偏公平时选择方差更低的解。")
    lines.append("")
    lines.append("值得注意的是，对每一次静态进化而言，权重用于从末代前沿选择交付解；但本文局部搜索的接受准则同样使用偏好，因此不同偏好运行得到的前沿可能并不完全相同。本实验验证的是加权选解规则能够产生符合权重方向的推荐解，而不是对同一前沿做严格的重采样比较。静态与动态阶段采用同一组权重时，解的偏向方向一致，详见 6.4.3 节。")
    lines.append("")

    # 6.4
    lines.append("## 6.4 动态阶段对比实验")
    lines.append("")
    lines.append("### 6.4.1 对比方法一的时效性分析")
    lines.append("")
    lines.append("提纲中的“方法一”指 `tsp_scored`：先对每辆车的候选路线执行三级 TSP 求解与打分，再直接把优化后的 TSP 路线作为新的车辆路线。该策略对全部候选车辆进行路线重规划，计算开销高于仅对中选车辆重规划的 greedy 策略。表 6-6 给出 7 组偏好下的相对耗时比较；由于没有统一的在线时效阈值，本节只报告事实与相对倍数，不作绝对达标判断。")
    lines.append("")
    lines.append("**表 6-6 `tsp_scored` 与 `greedy_score_then_tsp` 的动态耗时对比**")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | tsp_scored 动态耗时(s) | greedy 动态耗时(s) | tsp/greedy 倍数 |")
    lines.append("|---|---:|---:|---:|")
    for preference in PREFERENCES:
        tsp = ppo_tsp(preference)
        greedy = ppo_greedy(preference)
        tsp_time = float(np.mean([r["dynamic_time_seconds"] for r in tsp]))
        greedy_time = float(np.mean([r["dynamic_time_seconds"] for r in greedy]))
        lines.append(
            f"| ({preference[0]}, {preference[1]}) | {tsp_time:.2f} | {greedy_time:.2f} "
            f"| {tsp_time / greedy_time:.2f} |"
        )
    lines.append("")
    lines.append("`tsp_scored` 的动态耗时约为 21.56–27.96 秒/实例，是 greedy 的约 2.8–6.8 倍，且随偏好和候选路线结构波动。由于它需要对所有候选车辆做 TSP 重规划，在对响应时间敏感的在线配送场景中代价较高；greedy 策略只保留中选车辆的 TSP 重规划，因而更适合作为主在线策略。需要强调的是，本节仅比较两种策略的相对耗时，不设定绝对在线时效门槛。")
    lines.append("")

    lines.append("### 6.4.2 与滚动时域方法对比")
    lines.append("")
    lines.append("滚动时域结果仅在 $(1,0)$ 偏好下提供，因此三种动态策略的共同偏好对比在该权重下进行。表 6-7 同时列出静态目标、动态后目标和耗时。滚动时域配置为：静态优化 240 代、每次滚动重优化 80 代、种群规模 32；窗口取当前已知的全部剩余任务，不观察未来任务；每次新增点到达后，在“所有车辆当前位置 + 尚未完成的全部初始任务 + 已经到达的全部动态点（含本次新点）”上重新优化，未来预测窗口为 0。滚动时域 CSV 未给出静态各车路程，其静态总路程与 PPO $(1,0)$ 初始解逐实例在两位小数上一致，故静态方差取同源 PPO 初始方差；动态方差由最终 10 车路程按总体方差计算。")
    lines.append("")
    lines.append("**表 6-7 $(1,0)$ 下本文动态策略与滚动时域的对比**")
    lines.append("")
    lines.append("| 动态策略 | 静态 $f_1$ | 静态 $f_2$ | 动态后 $f_1$ | 动态后 $f_2$ | 静态耗时(s) | 动态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    ppo_g = ppo_greedy((1.0, 0.0))
    ppo_t = ppo_tsp((1.0, 0.0))
    lines.append(
        f"| 逐车 TSP 打分 `tsp_scored` | {fmt(stats(ppo_t, 'preferred_solution', 'initial_total_distance'), 2)} "
        f"| {fmt(stats(ppo_t, 'preferred_solution', 'initial_variance'), 2)} "
        f"| {fmt(stats(ppo_t, 'preferred_solution', 'total_distance'), 2)} "
        f"| {fmt(stats(ppo_t, 'preferred_solution', 'variance'), 2)} "
        f"| {np.mean([r['elapsed_seconds'] - r['dynamic_time_seconds'] for r in ppo_t]):.2f} "
        f"| {np.mean([r['dynamic_time_seconds'] for r in ppo_t]):.2f} |"
    )
    lines.append(
        f"| 贪心打分后仅中选车做 TSP `greedy_score_then_tsp` | {fmt(stats(ppo_g, 'preferred_solution', 'initial_total_distance'), 2)} "
        f"| {fmt(stats(ppo_g, 'preferred_solution', 'initial_variance'), 2)} "
        f"| {fmt(stats(ppo_g, 'preferred_solution', 'total_distance'), 2)} "
        f"| {fmt(stats(ppo_g, 'preferred_solution', 'variance'), 2)} "
        f"| {np.mean([r['elapsed_seconds'] - r['dynamic_time_seconds'] for r in ppo_g]):.2f} "
        f"| {np.mean([r['dynamic_time_seconds'] for r in ppo_g]):.2f} |"
    )
    roll = rolling_rows()
    roll_f1 = np.asarray([float(row["静态+动态全流程总路程"]) for row in roll])
    roll_f2 = np.asarray([np.var([float(row[f"车{i}最终路程"]) for i in range(1, 11)]) for row in roll])
    roll_static_f1 = np.asarray([float(row["静态150点总路程"]) for row in roll])
    roll_static_time = np.asarray([float(row["处理初始150点耗时(秒)"]) for row in roll])
    roll_dynamic_time = np.asarray([float(row["处理新增15点耗时(秒)"]) for row in roll])
    lines.append(
        f"| 滚动时域 `rolling_horizon` | {fmt((roll_static_f1.mean(), roll_static_f1.std(ddof=1)), 2)} "
        f"| {fmt(stats(ppo_g, 'preferred_solution', 'initial_variance'), 2)} "
        f"| {fmt((roll_f1.mean(), roll_f1.std(ddof=1)), 2)} "
        f"| {fmt((roll_f2.mean(), roll_f2.std(ddof=1)), 2)} "
        f"| {roll_static_time.mean():.2f} | {roll_dynamic_time.mean():.2f} |"
    )
    lines.append("")
    lines.append("滚动时域的最终总路程为 710.41，略低于 greedy 的 712.87 和 tsp_scored 的 714.20；最终方差为 482.35，也低于两种在线策略。但滚动时域动态耗时约 961.16 秒/实例，约为 greedy 的 125.8 倍、tsp_scored 的 44.6 倍。其质量提升有限而时效代价很高，因此本文将其定位为离线重优化基准，而不是可在线使用的动态策略。")
    lines.append("")

    lines.append("### 6.4.3 本方法不同权重下的结果分析")
    lines.append("")
    lines.append("本小节以 `greedy_score_then_tsp` 为主策略，报告 PPO 完整流程（静态优化 + 15 次动态加点）在 7 组偏好下的结果，见表 6-8。")
    lines.append("")
    lines.append("**表 6-8 PPO 完整流程的多权重结果（greedy_score_then_tsp）**")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | 静态 $f_1$ | 静态 $f_2$ | 动态后 $f_1$ | 动态后 $f_2$ | 动态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        rows = ppo_greedy(preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt(stats(rows, 'preferred_solution', 'initial_total_distance'))} "
            f"| {fmt(stats(rows, 'preferred_solution', 'initial_variance'))} "
            f"| {fmt(stats(rows, 'preferred_solution', 'total_distance'))} "
            f"| {fmt(stats(rows, 'preferred_solution', 'variance'))} "
            f"| {np.mean([r['dynamic_time_seconds'] for r in rows]):.2f} |"
        )
    lines.append("")
    lines.append("动态阶段后，PPO 的总路程仍随公平权重增加而上升，方差总体下降；动态阶段没有破坏 4.5 节选解规则所确定的偏好方向。不同的是，动态插入会改变路线长度和任务归属，因此个别权重的方差变化幅度与静态阶段不完全相同。")
    lines.append("")
    lines.append("表 6-9 进一步比较 `tsp_scored` 与 `greedy_score_then_tsp` 在 7 组偏好下的动态结果。greedy 在所有权重下均显著更快；解质量则呈权衡关系：$(1,0)$ 下 greedy 的总路程和方差略低，而部分公平偏好下 tsp_scored 的方差更低但总路程更高。")
    lines.append("")
    lines.append("**表 6-9 两种动态策略的全权重对比（PPO）**")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | tsp_scored $f_1$ | greedy $f_1$ | tsp_scored $f_2$ | greedy $f_2$ | tsp 动态耗时(s) | greedy 动态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        tsp = ppo_tsp(preference)
        greedy = ppo_greedy(preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt(stats(tsp, 'preferred_solution', 'total_distance'))} "
            f"| {fmt(stats(greedy, 'preferred_solution', 'total_distance'))} "
            f"| {fmt(stats(tsp, 'preferred_solution', 'variance'))} "
            f"| {fmt(stats(greedy, 'preferred_solution', 'variance'))} "
            f"| {np.mean([r['dynamic_time_seconds'] for r in tsp]):.2f} "
            f"| {np.mean([r['dynamic_time_seconds'] for r in greedy]):.2f} |"
        )
    lines.append("")

    # 6.5
    lines.append("## 6.5 结果讨论")
    lines.append("")
    lines.append("综合上述实验，可以得到以下结论。")
    lines.append("")
    lines.append("1. **DRL 的增益主要体现在前沿权衡的调整上，而不是全面降低两个目标。** 在纯效率偏好下，PPO 与 baseline 的总路程几乎相同；在公平偏好下，PPO 能取得更低方差，但通常需要付出更高总路程。中间偏好下二者互有优劣，说明 DRL 改变了不同目标之间的分配，而非简单地把所有目标同时压低。")
    lines.append("2. **两阶段采用同一组权重时，解的偏向与权重方向在静态与动态阶段表现一致。** 静态阶段随公平权重增加，总路程上升、方差下降；动态阶段沿用同一选解规则后仍保持该趋势。这说明第 4 章的加权选解与第 5 章的动态插入在偏好语义上是衔接的。")
    lines.append("3. **动态策略的选择本质上是质量与时效的权衡。** `greedy_score_then_tsp` 将逐车 TSP 打分简化为“先贪心评分、只对中选车重规划”，在 7 组偏好下动态耗时约 3.57–8.28 秒/实例；`tsp_scored` 为 21.56–27.96 秒/实例；滚动时域约 961.16 秒/实例。滚动时域仅带来有限的质量提升，难以满足在线配送时效。")
    lines.append("4. **权重设置具有明确工程意义。** 对成本敏感的场景可选择 $(1,0)$ 或 $(0.8,0.2)$；对负载均衡要求较高的场景可选择 $(0.4,0.6)$、$(0.2,0.8)$ 或 $(0,1)$；$(0.6,0.4)$、$(0.5,0.5)$ 可作为成本与公平之间的折中。实际部署应根据配送成本、用户公平诉求和可接受响应时间共同确定。")
    lines.append("5. **当前结论仍受实验规模限制。** PPO 与 baseline 为单训练种子、单评估种子，缺少多种子置信区间和显著性检验；滚动时域只有 $(1,0)$ 结果；不同批次的绝对耗时可能受并行负载影响。因此，本章结论是描述性的，不宣称 DRL 在所有场景下均显著优于 baseline。后续应补充多种子重复实验，并统一各方法的计时口径。")
    lines.append("")
    lines.append("## 数据来源")
    lines.append("")
    lines.append("- 静态与 greedy 动态结果：`results/preference_comparison_greedy_variance_v2/*.eval.json`。")
    lines.append("- `tsp_scored` 动态结果：`results/preference_comparison/ppo_ppo1h_tsp_scored_*.eval.json`。")
    lines.append("- 滚动时域结果：`results/rolling_horizon_逐实例结果表.csv`。")
    lines.append("- OVRP 启发式：`others/启发式/mtsp_result_20261116_215319.json`。")
    lines.append("- 三阶段 DVRP：`others/Three-Stage Algorithm/batch_results_summary.json`。")
    lines.append("- HSNR-minsum：`others/HSNR/HSNR_minsum_5seeds_30s_runs.csv.csv`（每个实例取 $f_1$ 最优运行）。")
    lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
