"""Build the experiment summary directory for the paper.

Copies every source file used, writes per-instance and mean/std CSV tables,
and renders the Chinese Markdown report.  No source result is modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = OUT / "data"
REPORT = OUT / "实验数据汇总.md"

PREFERENCES = [
    (1.0, 0.0), (0.8, 0.2), (0.6, 0.4), (0.5, 0.5),
    (0.4, 0.6), (0.2, 0.8), (0.0, 1.0),
]
STRATEGIES = ("greedy_score_then_tsp", "tsp_scored")

RB_DIR = ROOT / "results/ablation_random_init"
PPO_GREEDY_DIR = ROOT / "results/preference_comparison_greedy_variance_v2"
PPO_TSP_DIR = ROOT / "results/preference_comparison"
ROLLING_CSV = ROOT / "results/rolling_horizon_逐实例结果表.csv"

MANIFEST: list[dict] = []


def tag(preference: tuple[float, float]) -> str:
    return f"e{round(preference[0] * 100):03d}_f{round(preference[1] * 100):03d}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_source(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    MANIFEST.append({
        "source": str(source.relative_to(ROOT)),
        "copy": str(target.relative_to(OUT)),
        "bytes": source.stat().st_size,
        "sha256": sha256(source),
    })


def load_index(path: Path) -> dict[str, dict]:
    return {row["instance_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["results"]}


def mean_std(values) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    return float(array.mean()), float(array.std(ddof=1))


def objective_stats(rows: list[dict], key: str) -> tuple[float, float]:
    return mean_std(row[key] for row in rows)


def fmt_pair(pair: tuple[float, float], digits: int = 1) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def fmt_mean(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def make_record(method: str, initial: str, strategy: str, preference: tuple[float, float],
                instance_id: str, static_f1: float, static_f2: float,
                dynamic_f1: float, dynamic_f2: float, static_time: float,
                dynamic_time: float, total_time: float, rolling_time: float | None,
                source: str, note: str = "") -> dict:
    return {
        "方法": method,
        "初始解": initial,
        "动态策略": strategy,
        "效率权重": preference[0],
        "公平权重": preference[1],
        "实例ID": instance_id,
        "静态总路程": float(static_f1),
        "静态方差": float(static_f2),
        "动态后总路程": float(dynamic_f1),
        "动态后方差": float(dynamic_f2),
        "静态耗时(秒)": float(static_time),
        "动态耗时(秒)": float(dynamic_time),
        "总耗时(秒)": float(total_time),
        "滚动重优化耗时(秒)": rolling_time,
        "源文件": source,
        "备注": note,
    }


def build_records() -> list[dict]:
    records: list[dict] = []
    ppo_efficiency_static: dict[str, dict] = {}

    for preference in PREFERENCES:
        suffix = tag(preference)
        rb_source = RB_DIR / f"baseline_random_init_greedy_score_then_tsp_{suffix}.eval.json"
        pg_source = PPO_GREEDY_DIR / f"ppo_ppo1h_greedy_score_then_tsp_{suffix}.eval.json"
        pt_source = PPO_TSP_DIR / f"ppo_ppo1h_tsp_scored_{suffix}.eval.json"

        rb_copy = DATA / "random_initial_baseline_greedy" / rb_source.name
        pg_copy = DATA / "constructive_ppo_greedy" / pg_source.name
        pt_copy = DATA / "constructive_ppo_tsp_scored" / pt_source.name
        for source, target in ((rb_source, rb_copy), (pg_source, pg_copy), (pt_source, pt_copy)):
            copy_source(source, target)

        rb_rows = load_index(rb_source)
        pg_rows = load_index(pg_source)
        pt_rows = load_index(pt_source)
        reference_ids = set(rb_rows)
        assert set(pg_rows) == reference_ids and set(pt_rows) == reference_ids

        if preference == (1.0, 0.0):
            ppo_efficiency_static = pg_rows

        for instance_id in sorted(reference_ids):
            rb = rb_rows[instance_id]
            pg = pg_rows[instance_id]
            pt = pt_rows[instance_id]
            rb_pref = rb["preferred_solution"]
            pg_pref = pg["preferred_solution"]
            pt_pref = pt["preferred_solution"]

            # The static phase is independent of the dynamic strategy.
            assert np.isclose(pg_pref["initial_total_distance"], pt_pref["initial_total_distance"])
            assert np.isclose(pg_pref["initial_variance"], pt_pref["initial_variance"])

            for method, initial, strategy, row, pref, source_rel in (
                ("随机初始解 NSGA-III baseline", "随机", "greedy_score_then_tsp", rb, rb_pref, rb_source),
                ("构造初始解 PPO", "构造式", "greedy_score_then_tsp", pg, pg_pref, pg_source),
                ("构造初始解 PPO", "构造式", "tsp_scored", pt, pt_pref, pt_source),
            ):
                dynamic_time = float(row["dynamic_time_seconds"])
                total_time = float(row["elapsed_seconds"])
                records.append(make_record(
                    method, initial, strategy, preference, instance_id,
                    pref["initial_total_distance"], pref["initial_variance"],
                    pref["total_distance"], pref["variance"],
                    total_time - dynamic_time, dynamic_time, total_time, None,
                    str(source_rel.relative_to(ROOT)),
                ))

    # Rolling horizon: source only contains preference (1,0).  Its static f1
    # matches the PPO (1,0) initial solution at the CSV's two-decimal precision,
    # so static f2 is linked from that same initial solution.  Dynamic f2 is
    # computed from the ten final vehicle lengths with population variance.
    rolling_copy = DATA / "rolling_horizon" / ROLLING_CSV.name
    copy_source(ROLLING_CSV, rolling_copy)
    with ROLLING_CSV.open(encoding="utf-8-sig", newline="") as handle:
        rolling_rows = [row for row in csv.DictReader(handle) if row["实例ID"] != "均值"]
    assert len(rolling_rows) == 20
    assert {row["实例ID"] for row in rolling_rows} == set(ppo_efficiency_static)

    for row in rolling_rows:
        instance_id = row["实例ID"]
        ppo_pref = ppo_efficiency_static[instance_id]["preferred_solution"]
        static_f1 = float(row["静态150点总路程"])
        assert round(ppo_pref["initial_total_distance"], 2) == static_f1
        final_lengths = np.asarray([float(row[f"车{i}最终路程"]) for i in range(1, 11)])
        static_time = float(row["处理初始150点耗时(秒)"])
        dynamic_time = float(row["处理新增15点耗时(秒)"])
        records.append(make_record(
            "构造初始解 PPO + 滚动时域", "构造式（同 PPO(1,0) 初始解）", "rolling_horizon",
            (1.0, 0.0), instance_id, static_f1, ppo_pref["initial_variance"],
            float(row["静态+动态全流程总路程"]), float(final_lengths.var(ddof=0)),
            static_time, dynamic_time, static_time + dynamic_time,
            float(row["其中15次滚动重优化计算(秒)"]), str(ROLLING_CSV.relative_to(ROOT)),
            "静态方差取同源 PPO(1,0) 初始解；动态方差由最终 10 车路程按总体方差计算",
        ))

    return records


def write_csvs(records: list[dict]) -> None:
    per_instance = OUT / "逐实例汇总.csv"
    with per_instance.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    groups: dict[tuple, list[dict]] = {}
    for row in records:
        key = (row["方法"], row["初始解"], row["动态策略"], row["效率权重"], row["公平权重"])
        groups.setdefault(key, []).append(row)

    aggregate_rows = []
    for key, rows in sorted(groups.items()):
        method, initial, strategy, efficiency, fairness = key
        item = {
            "方法": method, "初始解": initial, "动态策略": strategy,
            "效率权重": efficiency, "公平权重": fairness, "实例数": len(rows),
        }
        for field in ("静态总路程", "静态方差", "动态后总路程", "动态后方差"):
            mean, std = objective_stats(rows, field)
            item[f"{field}均值"] = mean
            item[f"{field}标准差"] = std
        for field in ("静态耗时(秒)", "动态耗时(秒)", "总耗时(秒)", "滚动重优化耗时(秒)"):
            values = [row[field] for row in rows if row[field] is not None]
            item[f"{field}均值"] = float(np.mean(values)) if values else None
        aggregate_rows.append(item)

    aggregate = OUT / "均值标准差汇总.csv"
    with aggregate.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)


def select(records: list[dict], method: str, strategy: str, preference: tuple[float, float]) -> list[dict]:
    return [row for row in records if row["方法"] == method and row["动态策略"] == strategy
            and row["效率权重"] == preference[0] and row["公平权重"] == preference[1]]


def write_markdown(records: list[dict]) -> None:
    lines: list[str] = []
    lines.append("# 实验数据汇总：随机初始解 baseline、构造初始解 PPO 与三种动态策略")
    lines.append("")
    lines.append("## 1. 数据范围与统一口径")
    lines.append("")
    lines.append("- 测试集：`data/test_150x10_compatible`，20 个实例；每个实例 150 个初始任务、10 辆车、15 个动态任务。")
    lines.append("- 静态阶段：动态点到达前的 150 点方案；动态阶段：15 次加点并执行完毕后的最终路线。")
    lines.append("- 第一目标 $f_1$：总行驶路程；第二目标 $f_2$：10 辆车路径长度的**总体方差**（`ddof=0`），不是标准差或极差。")
    lines.append("- 客观指标均为 20 个实例的均值 ± 样本标准差；耗时为 20 个实例均值。")
    lines.append("- 随机初始解 baseline 与构造初始解 PPO 的动态阶段均使用 `greedy_score_then_tsp`（贪心打分后仅中选车做 TSP）。")
    lines.append("- PPO 的另外两种动态策略为 `tsp_scored`（逐车 TSP 打分）与 `rolling_horizon`（滚动时域）。滚动时域源数据仅含偏好 $(1,0)$，不补造其他权重。")
    lines.append("- 仓库内 JSON 的选解沿用前沿内 min-max 归一化加权，第二目标即方差；本汇总所有 $f_2$ 列统一按方差计算。")
    lines.append("")
    lines.append("### 数据来源")
    lines.append("")
    lines.append("| 数据 | 源目录/文件 | 用途 |")
    lines.append("|---|---|---|")
    lines.append("| 随机初始解 baseline | `results/ablation_random_init/baseline_random_init_greedy_score_then_tsp_*.eval.json` | 随机初始解 + 完整 NSGA-III，动态用 greedy |")
    lines.append("| 构造初始解 PPO（greedy） | `results/preference_comparison_greedy_variance_v2/ppo_ppo1h_greedy_score_then_tsp_*.eval.json` | 构造初始解 + PPO，动态用 greedy |")
    lines.append("| 构造初始解 PPO（tsp_scored） | `results/preference_comparison/ppo_ppo1h_tsp_scored_*.eval.json` | 构造初始解 + PPO，动态用逐车 TSP 打分 |")
    lines.append("| 滚动时域 | `results/rolling_horizon_逐实例结果表.csv` | 仅偏好 $(1,0)$ |")
    lines.append("")
    lines.append("> 滚动时域 CSV 未给出静态各车路程，因此静态方差不能直接计算；其静态总路程与 PPO $(1,0)$ 初始解逐实例在 CSV 两位小数上完全一致，故静态方差取同源 PPO 初始方差。动态方差由 CSV 的最终 10 车路程按总体方差计算。")
    lines.append("")

    # 静态：随机 baseline vs PPO
    lines.append("## 2. 静态阶段：随机初始解 baseline vs 构造初始解 PPO")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | 随机 baseline $f_1$ | PPO $f_1$ | 随机 baseline $f_2$ | PPO $f_2$ | 随机 baseline 静态耗时(s) | PPO 静态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        rb = select(records, "随机初始解 NSGA-III baseline", "greedy_score_then_tsp", preference)
        ppo = select(records, "构造初始解 PPO", "greedy_score_then_tsp", preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt_pair(objective_stats(rb, '静态总路程'))} | {fmt_pair(objective_stats(ppo, '静态总路程'))} "
            f"| {fmt_pair(objective_stats(rb, '静态方差'))} | {fmt_pair(objective_stats(ppo, '静态方差'))} "
            f"| {fmt_mean(np.mean([r['静态耗时(秒)'] for r in rb]))} | {fmt_mean(np.mean([r['静态耗时(秒)'] for r in ppo]))} |"
        )
    lines.append("")

    # 动态 greedy：随机 baseline vs PPO
    lines.append("## 3. 动态阶段（greedy_score_then_tsp）：随机初始解 baseline vs 构造初始解 PPO")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | 随机 baseline $f_1$ | PPO $f_1$ | 随机 baseline $f_2$ | PPO $f_2$ | 随机 baseline 动态耗时(s) | PPO 动态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        rb = select(records, "随机初始解 NSGA-III baseline", "greedy_score_then_tsp", preference)
        ppo = select(records, "构造初始解 PPO", "greedy_score_then_tsp", preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt_pair(objective_stats(rb, '动态后总路程'))} | {fmt_pair(objective_stats(ppo, '动态后总路程'))} "
            f"| {fmt_pair(objective_stats(rb, '动态后方差'))} | {fmt_pair(objective_stats(ppo, '动态后方差'))} "
            f"| {fmt_mean(np.mean([r['动态耗时(秒)'] for r in rb]))} | {fmt_mean(np.mean([r['动态耗时(秒)'] for r in ppo]))} |"
        )
    lines.append("")

    # 三策略共同偏好
    lines.append("## 4. 构造初始解 PPO 的三种动态策略对比（共同偏好 $(1,0)$）")
    lines.append("")
    lines.append("| 动态策略 | 静态 $f_1$ | 静态 $f_2$ | 动态后 $f_1$ | 动态后 $f_2$ | 静态耗时(s) | 动态耗时(s) | 其中滚动重优化(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for strategy, label in (
        ("tsp_scored", "逐车 TSP 打分"),
        ("greedy_score_then_tsp", "贪心打分后仅中选车做 TSP"),
        ("rolling_horizon", "滚动时域"),
    ):
        rows = select(records, "构造初始解 PPO + 滚动时域" if strategy == "rolling_horizon" else "构造初始解 PPO",
                      strategy, (1.0, 0.0))
        rolling_values = [r["滚动重优化耗时(秒)"] for r in rows if r["滚动重优化耗时(秒)"] is not None]
        lines.append(
            f"| {label} (`{strategy}`) "
            f"| {fmt_pair(objective_stats(rows, '静态总路程'), 2)} | {fmt_pair(objective_stats(rows, '静态方差'), 2)} "
            f"| {fmt_pair(objective_stats(rows, '动态后总路程'), 2)} | {fmt_pair(objective_stats(rows, '动态后方差'), 2)} "
            f"| {fmt_mean(np.mean([r['静态耗时(秒)'] for r in rows]))} "
            f"| {fmt_mean(np.mean([r['动态耗时(秒)'] for r in rows]))} "
            f"| {fmt_mean(np.mean(rolling_values)) if rolling_values else '—'} |"
        )
    lines.append("")
    lines.append("> 滚动时域仅提供 $(1,0)$，因此三种策略的严格共同偏好对比只能在该权重下进行。")
    lines.append("")

    # 两策略全权重
    lines.append("## 5. PPO 两种仓库内动态策略的全权重结果")
    lines.append("")
    lines.append("| 偏好 $(w_1,w_2)$ | tsp_scored $f_1$ | greedy $f_1$ | tsp_scored $f_2$ | greedy $f_2$ | tsp_scored 动态耗时(s) | greedy 动态耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for preference in PREFERENCES:
        tsp = select(records, "构造初始解 PPO", "tsp_scored", preference)
        greedy = select(records, "构造初始解 PPO", "greedy_score_then_tsp", preference)
        lines.append(
            f"| ({preference[0]}, {preference[1]}) "
            f"| {fmt_pair(objective_stats(tsp, '动态后总路程'))} | {fmt_pair(objective_stats(greedy, '动态后总路程'))} "
            f"| {fmt_pair(objective_stats(tsp, '动态后方差'))} | {fmt_pair(objective_stats(greedy, '动态后方差'))} "
            f"| {fmt_mean(np.mean([r['动态耗时(秒)'] for r in tsp]))} | {fmt_mean(np.mean([r['动态耗时(秒)'] for r in greedy]))} |"
        )
    lines.append("")

    # 观察
    lines.append("## 6. 简要观察")
    lines.append("")
    rb10 = select(records, "随机初始解 NSGA-III baseline", "greedy_score_then_tsp", (1.0, 0.0))
    ppo10 = select(records, "构造初始解 PPO", "greedy_score_then_tsp", (1.0, 0.0))
    lines.append(
        f"- **初始解构造的贡献很大**：在 $(1,0)$ 下，随机初始解 baseline 的静态 $f_1/f_2$ 为 "
        f"{fmt_pair(objective_stats(rb10, '静态总路程'))} / {fmt_pair(objective_stats(rb10, '静态方差'))}，"
        f"构造初始解 PPO 为 {fmt_pair(objective_stats(ppo10, '静态总路程'))} / {fmt_pair(objective_stats(ppo10, '静态方差'))}；"
        "动态阶段后差距仍然显著。"
    )
    rolling = select(records, "构造初始解 PPO + 滚动时域", "rolling_horizon", (1.0, 0.0))
    greedy = select(records, "构造初始解 PPO", "greedy_score_then_tsp", (1.0, 0.0))
    tsp = select(records, "构造初始解 PPO", "tsp_scored", (1.0, 0.0))
    lines.append(
        f"- **三种动态策略的质量—时效权衡**：$(1,0)$ 下滚动时域最终 $f_1/f_2$ 为 "
        f"{fmt_pair(objective_stats(rolling, '动态后总路程'), 2)} / {fmt_pair(objective_stats(rolling, '动态后方差'), 2)}，"
        f"greedy 为 {fmt_pair(objective_stats(greedy, '动态后总路程'), 2)} / {fmt_pair(objective_stats(greedy, '动态后方差'), 2)}，"
        f"tsp_scored 为 {fmt_pair(objective_stats(tsp, '动态后总路程'), 2)} / {fmt_pair(objective_stats(tsp, '动态后方差'), 2)}。"
        f"滚动时域动态耗时 {fmt_mean(np.mean([r['动态耗时(秒)'] for r in rolling]))} s，约为 greedy 的 "
        f"{np.mean([r['动态耗时(秒)'] for r in rolling]) / np.mean([r['动态耗时(秒)'] for r in greedy]):.1f} 倍，"
        "质量提升有限但时效代价很高，适合作为离线重优化基准而非在线策略。"
    )
    lines.append("- **权重趋势**：随机 baseline 与 PPO 在 7 组偏好下总体呈现公平权重增加、总路程上升、方差下降的趋势（随机 baseline 动态方差在 $(0.2,0.8)\\to(0,1)$ 处略有回升），说明第二目标确实为方差且加权选解口径一致。")
    lines.append("- **计时注意**：JSON 的静态耗时由 `elapsed_seconds - dynamic_time_seconds` 得到；不同批次的绝对耗时可能受并行负载影响，跨批次比较应只看量级，同批次内比较更可靠。")
    lines.append("")

    lines.append("## 7. 文件清单")
    lines.append("")
    lines.append("- `实验数据汇总.md`：本报告。")
    lines.append("- `逐实例汇总.csv`：22 组配置 × 20 实例的逐实例长表。")
    lines.append("- `均值标准差汇总.csv`：22 组配置的均值、标准差与耗时汇总。")
    lines.append("- `data/random_initial_baseline_greedy/`：随机初始解 baseline 的 7 份原始评估 JSON 副本。")
    lines.append("- `data/constructive_ppo_greedy/`：构造初始解 PPO + greedy 的 7 份原始评估 JSON 副本。")
    lines.append("- `data/constructive_ppo_tsp_scored/`：构造初始解 PPO + tsp_scored 的 7 份原始评估 JSON 副本。")
    lines.append("- `data/rolling_horizon/`：滚动时域原始 CSV 副本。")
    lines.append("- `data/source_batch_status/`：三个来源目录的批次完成状态副本。")
    lines.append("- `source_manifest.json`：源文件、副本、字节数与 SHA-256 清单。")
    lines.append("- `build_summary.py`：本汇总的生成脚本，可复跑。")
    lines.append("")

    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    records = build_records()
    write_csvs(records)
    write_markdown(records)

    for source in (
        RB_DIR / "batch_status.json",
        PPO_GREEDY_DIR / "batch_status.json",
        PPO_TSP_DIR / "batch_status.json",
    ):
        target = DATA / "source_batch_status" / f"{source.parent.name}_batch_status.json"
        copy_source(source, target)

    manifest_path = OUT / "source_manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}")
    print(f"records={len(records)}, copied_files={len(MANIFEST)}")


if __name__ == "__main__":
    main()
