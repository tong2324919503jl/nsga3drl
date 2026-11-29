"""Generate Figure 4-1: static-stage pipeline flowchart (PNG + vector PDF).

Run: python3 paper/figures/make_fig4_1.py
Requires: matplotlib, Noto Sans CJK SC font.

Spacing grid (data units): stage gap 4.0, main-chain row gap 3.0,
panel header zone 6.2, panel bottom pad 2.0; side cards share row centers.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

# Single font for the whole figure (CJK + Latin + mathtext): Noto Sans CJK SC.
# Per-glyph fallback from DejaVu to the CJK TTC does not work, so mathtext is
# pointed at the same family (variables upright) instead of mixing families.
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["mathtext.fontset"] = "custom"
for _key in ("rm", "it", "bf", "sf", "tt", "cal"):
    plt.rcParams[f"mathtext.{_key}"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

INK = "#333333"
SIDE = "#6b7280"
ACCENT = "#1d4ed8"
PANEL = "#fbfcfe"
PANEL_EDGE = "#9aa4b2"
DRL_FILL = "#e8f0fe"
SIDE_FILL = "#f4f6f8"
INPUT_FILL = "#eef2f7"

GAP_STAGE = 4.0
GAP_ROW = 3.0
HEADER_ZONE = 6.2
PAD_BOTTOM = 2.0

fig = plt.figure(figsize=(7.6, 9.956))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 131)
ax.set_aspect("equal")
ax.axis("off")


def card(cx, cy, w, h, text, fc="white", ec="#3f3f3f", fs=8.6, lw=1.05, ls="-",
         tc="black", round_size=1.2):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={round_size}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
            linespacing=1.45, zorder=3)


def panel(cx, cy, w, h, num, title):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=1.6",
        fc=PANEL, ec=PANEL_EDGE, lw=0.9, zorder=0))
    bx, by = cx - w / 2 + 3.2, cy + h / 2 - 2.7
    ax.text(bx, by, f"阶段 {num}　{title}", ha="left", va="center", fontsize=10,
            fontweight="bold", color="#111111", zorder=3)


def rounded_path(points, rad=1.8):
    verts, codes = [points[0]], [MPath.MOVETO]
    for i in range(1, len(points) - 1):
        prev, cur, nxt = points[i - 1], points[i], points[i + 1]
        d1 = (cur[0] - prev[0], cur[1] - prev[1])
        d2 = (nxt[0] - cur[0], nxt[1] - cur[1])
        l1 = (d1[0] ** 2 + d1[1] ** 2) ** 0.5
        l2 = (d2[0] ** 2 + d2[1] ** 2) ** 0.5
        r = min(rad, l1 / 2, l2 / 2)
        entry = (cur[0] - d1[0] / l1 * r, cur[1] - d1[1] / l1 * r)
        exit_ = (cur[0] + d2[0] / l2 * r, cur[1] + d2[1] / l2 * r)
        verts += [entry, cur, exit_]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(points[-1])
    codes.append(MPath.LINETO)
    return MPath(verts, codes)


HEAD = 0.4 * 12 / (7.6 * 72 / 100)  # '-|>' head length in data units


def flow(points, color=INK, lw=1.4, ls="-", arrow=True, rad=1.8):
    pts = list(points)
    base = None
    if arrow:
        # Stop the line at the arrowhead base and draw the head alone: an
        # annotate tail starting at the corner vertex would fork against the
        # rounded corner ("two tails").
        dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        length = (dx * dx + dy * dy) ** 0.5
        base = (pts[-1][0] - dx / length * HEAD, pts[-1][1] - dy / length * HEAD)
        pts[-1] = base
    ax.add_patch(PathPatch(rounded_path(pts, rad), fill=False, ec=color,
                           lw=lw, ls=ls, zorder=1, capstyle="round"))
    if arrow:
        ax.annotate("", xy=points[-1], xytext=base, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    shrinkA=0, shrinkB=0, mutation_scale=12))


def label(x, y, text, fs=7.6, color=INK, ha="left", rot=0):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va="center",
            rotation=rot, zorder=5)


# ---- vertical stack: every stage gap = GAP_STAGE ----
y = 128.5
input_h = 5.5
input_cy = y - input_h / 2
p1_top = y - input_h - GAP_STAGE
p1_h = HEADER_ZONE + 9 + PAD_BOTTOM
p2_top = p1_top - p1_h - GAP_STAGE
rows = [7.5, 7, 9, 7, 7.5, 4.0]  # state, crossover, DRL, mutation, selection, diamond
p2_h = HEADER_ZONE + sum(rows) + GAP_ROW * (len(rows) - 1) + PAD_BOTTOM
p3_top = p2_top - p2_h - GAP_STAGE
p3_h = HEADER_ZONE + 8 + PAD_BOTTOM
dyn_top = p3_top - p3_h - GAP_STAGE
dyn_h = 6.0

# ---- input ----
card(50, input_cy, 72, input_h,
     "输入：静态实例 $I$（$n$ 任务、$m$ 辆车、各车起点、偏好 $(w_1,w_2)$），种群 $N$、代数 $G$",
     fc=INPUT_FILL, ec=SIDE, lw=1.1, fs=8.4, round_size=2.6)
flow([(50, y - input_h), (50, p1_top)])

# ---- stage 1 ----
panel(50, p1_top - p1_h / 2, 88, p1_h, "1", "初始解构造层（§4.2）")
s1_top = p1_top - HEADER_ZONE
card(50, s1_top - 4.5, 82, 9,
     "构造式种子 85%：聚类 / 扇区扫描 / 最近起点（$i\\,\\mathrm{mod}\\,3$ 轮换＋轻量扰动）\n"
     "每种子有界局部搜索，随机个体 15%（非空修复）")
flow([(50, p1_top - p1_h), (50, p2_top)])
label(51.5, (p1_top - p1_h + p2_top) / 2, "$P_0$（$N$ 个合法个体）")

# ---- stage 2 ----
panel(50, p2_top - p2_h / 2, 92, p2_h, "2", "DRL 增强 NSGA-III 进化层（§4.3–4.4）")
tops = []
cur = p2_top - HEADER_ZONE
for h in rows:
    tops.append(cur)
    cur -= h + GAP_ROW
cy = [t - h / 2 for t, h in zip(tops, rows)]
b1, b2, b3, b4, b5, dm = cy
card(36, b1, 50, rows[0],
     "种群状态 $s_t$（26 维数值特征）\n进度 · HV · 目标分布 · 前沿结构 · 偏好 · 算子信用", fs=8.4)
card(36, b2, 50, rows[1],
     "二元锦标赛父代选择 → OX 交叉\n生成 $N$ 个候选子代（待变异）")
card(36, b3, 50, rows[2],
     "DRL 决策点：PPO 策略 $\\pi(\\cdot\\mid s_t)$ → 4 算子分布\n"
     "训练：逐子代采样｜评估：确定性配额（保底 1＋最大余数）",
     fc=DRL_FILL, ec=ACCENT, lw=1.6, fs=8.4)
card(36, b4, 50, rows[3],
     "逐子代变异：swap / inversion / relocate / separator_shift\n→ 空路线修复（任务迁移）", fs=8.4)
card(36, b5, 50, rows[4],
     "环境选择：非支配排序＋参考方向 niching\n$P_t\\cup C_t$ → $P_{t+1}$（规模 $N$）", fs=8.4)
card(80, b3, 26, 8,
     "逐代记录\nHV 增量与算子信用", fs=8.2, ec=SIDE, lw=1.0, fc=SIDE_FILL)
card(80, b5, 26, 9,
     "精英局部搜索\n每 $K_{\\text{elite}}$ 代、前沿前 $K_e$\n有界评估预算\n偏好加权接受", fs=8.2, ec=SIDE, lw=1.0, fc=SIDE_FILL)

for i in range(4):
    flow([(36, tops[i] - rows[i]), (36, tops[i + 1])])
flow([(61, b4), (64, b4), (64, b3), (67, b3)], rad=1.5)
label(62.6, (b4 + b3) / 2, "HV / 信用", fs=7.0, ha="center", rot=90)

# feedback: recorder -> next-generation state (enter from the right edge)
flow([(80, b3 + 4), (80, b1), (61, b1)],
     color=ACCENT, lw=1.3, ls=(0, (5, 2.5)), rad=1.5)
label(70.5, b1 + 1.6, "算子信用 / HV → 下一代状态", fs=7.5, color=ACCENT, ha="center")

# elite local search: read elites from / write improved elites back to selection
flow([(61, b5 + 1.5), (67, b5 + 1.5)])
label(64, b5 + 3.1, "前沿前 2", fs=7.2, ha="center")
flow([(67, b5 - 1.5), (61, b5 - 1.5)])
label(64, b5 - 3.1, "改进写回", fs=7.2, ha="center")

# generation loop through an explicit t < G decision
dm_top, dm_bot = tops[5], tops[5] - rows[5]
flow([(36, b5 - rows[4] / 2), (36, dm_top)])
ax.add_patch(plt.Polygon(
    [(36, dm_top), (42.5, dm), (36, dm_bot), (29.5, dm)],
    closed=True, fc="white", ec="#3f3f3f", lw=1.05, zorder=2))
ax.text(36, dm, "$t<G$?", ha="center", va="center", fontsize=8.2, zorder=3)
flow([(29.5, dm), (7.5, dm), (7.5, b1), (11, b1)], rad=2.0)
label(18.5, dm + 1.6, "是：$t\\leftarrow t+1$", fs=7.6, ha="center")
flow([(36, dm_bot), (36, p3_top)])
label(37.5, dm_bot - 1.0, "否：输出末代种群 $P_G$", fs=7.6)

# ---- stage 3 ----
panel(50, p3_top - p3_h / 2, 88, p3_h, "3", "权重选解层（§4.5）")
s3_top = p3_top - HEADER_ZONE
card(50, s3_top - 4, 82, 8,
     "末代帕累托前沿 $F$：前沿内 min-max 归一化\n"
     "$x^{*}=\\mathrm{argmin}_{x\\in F}\\,[w_1\\tilde{f}_1(x)+w_2\\tilde{f}_2(x)]$ → 交付方案 $R^{*}$")
flow([(50, p3_top - p3_h), (50, dyn_top)])
label(51.5, (p3_top - p3_h + dyn_top) / 2, "$R^{*}$＋各车路径长度")

# ---- dynamic executor (out of scope) ----
card(50, dyn_top - dyn_h / 2, 82, dyn_h,
     "第 5 章动态处理",
     fc="white", ec=SIDE, lw=1.1, ls=(0, (5, 3)), tc="#444444", fs=8.2)

out = Path(__file__).resolve().parent
fig.savefig(out / "fig4_1_static_pipeline.png", dpi=300)
fig.savefig(out / "fig4_1_static_pipeline.pdf")
print("saved", out / "fig4_1_static_pipeline.png", "and .pdf")