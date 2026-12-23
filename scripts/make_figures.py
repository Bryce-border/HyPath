"""Generate all paper figures from the saved experiment artefacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.edgecolor": "#3c4a41",
    "axes.labelcolor": "#1b2a24",
    "xtick.color": "#3c4a41",
    "ytick.color": "#3c4a41",
    "text.color": "#1b2a24",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

INK = "#1b2a24"
GREEN = "#2f6a50"
GREEN_D = "#1f4d3a"
GREEN_L = "#7fa08d"
SAGE = "#c7d5cb"
GOLD = "#c6a35a"
ACCENT = "#c2492b"
ACCENT_L = "#e7a18e"
GRAY = "#8d9288"
PAPER = "#faf7ef"


def save(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, lw=1.1, fs=9.5, color=INK, bold=False, ls="-", rounding=0.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rounding}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=color, fontweight="bold" if bold else "normal", linespacing=1.45, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.1, style="-|>", ls="-", rad=0.0, ms=8):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                        linewidth=lw, color=color, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.6, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 100, 52, facecolor=PAPER, edgecolor="none", zorder=0))

    # top band: semantic and structural priors
    ax.text(1.2, 50.2, "语义与结构先验", fontsize=11, fontweight="bold", color=GREEN_D)
    p1x, p2x, p3x, py, ph = 13.0, 38.0, 67.0, 39.6, 8.8
    box(ax, p1x, py, 22.0, ph,
        "表面词面先验\nTF-IDF(1,2) × 18 个有向关系\n+ 人工关系线索归一化",
        fc="#f2f7f3", ec=GREEN, fs=9.0)
    box(ax, p2x, py, 26.0, ph,
        "大模型目标关系先验\nQwen2.5-1.5B-Instruct 少样本 9 类\n+ 共享关系线索融合与目标校正",
        fc="#fdf1ec", ec=ACCENT, fs=9.0)
    box(ax, p3x, py, 31.0, ph,
        "结构与类型先验\n跳数规则（共享 / 嵌套 / 共现）\n答案类型约束 · 往返骨架一致性",
        fc="#f6f4ea", ec=GOLD, fs=9.0)

    # main row
    y, h = 21.0, 11.0
    box(ax, 1.0, y, 11.0, h, "输入\n自然语言问句\n+ [主题实体]", fc="#ffffff", fs=9.2)
    box(ax, 15.0, y, 13.0, h, "实体链接\n模板去实体化\n< E > 占位", fc="#ffffff", fs=9.2)

    # search container
    sx, sy, sw, sh = 31.5, 13.2, 37.0, 23.0
    ax.add_patch(FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.30,rounding_size=1.0",
                                linewidth=1.4, edgecolor=GREEN_D, facecolor="#f4f8f5",
                                linestyle=(0, (5, 3)), zorder=2))
    ax.text(sx + sw / 2, 34.5, "HyPath 混合路径搜索（关系骨架 × 实体传播）", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=GREEN_D)
    b1x, b2x, b3x, by, bw, bh = 33.0, 45.0, 57.0, 22.0, 10.2, 9.6
    box(ax, b1x, by, bw, bh, "A* 启发式\n乐观语义上界\nf = g + h", fc="#ffffff", ec=GREEN, fs=8.8, bold=True)
    box(ax, b2x, by, bw, bh, "MCTS 探索\nUCT 选择\n随机 rollout", fc="#ffffff", ec=GREEN, fs=8.8, bold=True)
    box(ax, b3x, by, bw, bh, "遗传算法\n交叉 / 变异\n精英保留", fc="#ffffff", ec=GREEN, fs=8.8, bold=True)
    arrow(ax, b1x + bw + 0.3, by + bh / 2, b2x - 0.3, by + bh / 2, color=GREEN_D, lw=1.2, ms=8)
    arrow(ax, b2x + bw + 0.3, by + bh / 2, b3x - 0.3, by + bh / 2, color=GREEN_D, lw=1.2, ms=8)
    ax.text(sx + sw / 2, 16.6, "统一语义打分：关系先验 + 跳数先验 + 答案类型 + 往返结构　｜　实体集合传播验证可达性",
            ha="center", va="center", fontsize=8.4, color="#3c4a41")

    # downstream
    box(ax, 71.5, y, 11.8, h, "Top-K\n候选骨架\n+ 可达答案集", fc="#ffffff", fs=9.0)
    box(ax, 87.0, 26.0, 11.8, 9.6, "对比式证据\nbge-small\n正 / 负证据边距", fc="#f6f4ea", ec=GOLD, fs=8.8)
    box(ax, 87.0, 13.6, 11.8, 9.6, "校准与决策\nLogistic 置信校准\n阈值 τ 拒答", fc="#fdf1ec", ec=ACCENT, fs=8.8)
    box(ax, 69.0, 1.6, 29.8, 7.6,
        "输出：答案集合 · 推理路径 · 校准置信度\n证据不足则拒答（ABSTAIN）",
        fc=INK, ec=INK, color="#faf7ef", fs=8.8, bold=False)

    # flow arrows
    arrow(ax, 12.2, y + h / 2, 14.8, y + h / 2)
    arrow(ax, 28.2, y + h / 2, 31.2, y + h / 2)
    arrow(ax, 68.8, y + h / 2, 71.3, y + h / 2)
    arrow(ax, 83.5, 26.5, 86.8, 30.8)
    arrow(ax, 93.0, 25.8, 93.0, 23.4)
    arrow(ax, 93.0, 13.4, 93.0, 9.4)

    # priors feeding the search box
    arrow(ax, 24.0, py - 0.2, 36.0, 36.0, color=GREEN, lw=1.0, rad=0.04)
    arrow(ax, 51.0, py - 0.2, 51.0, 36.0, color=ACCENT, lw=1.0)
    arrow(ax, 73.0, py - 0.2, 64.0, 36.0, color=GOLD, lw=1.0, rad=-0.04)

    # footnotes
    ax.text(1.2, 7.4, "离线：模板级 LLM 先验缓存（517 个模板）· 900 条小样本校准（每跳 300 条）· 900 条掩蔽对照",
            fontsize=8.5, color="#3c4a41")
    ax.text(1.2, 4.4, "在线：A* → MCTS → GA 候选合并，证据重排后经 13 维特征校准，输出答案或拒答",
            fontsize=8.5, color="#3c4a41")
    save(fig, "fig_architecture.png")


# ---------------------------------------------------------------------------
def fig_main_results():
    tab = json.loads((RES / "table_main.json").read_text(encoding="utf-8"))
    methods = [
        ("surface_beam", "Surface-Beam", "#b7c2b8"),
        ("llm_beam", "LLM-Beam", "#d8c69d"),
        ("mcts", "MCTS", "#9bb5a4"),
        ("ga", "GA", "#6e9682"),
        ("astar", "A*", "#3f6e58"),
        ("full_no_calibration", "HyPath（无校准）", ACCENT),
        ("full", "HyPath（完整）", "#16211b"),
    ]
    x = np.arange(3)
    w = 0.115
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    for i, (m, name, color) in enumerate(methods):
        vals = [tab[m][f"cov{h}"] * 100 for h in (1, 2, 3)]
        bars = ax.bar(x + (i - 3) * w, vals, width=w, label=name, color=color,
                      edgecolor="white", linewidth=0.5, zorder=3)
        if i in (5, 6):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=6.6, color=color, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["1-hop", "2-hop", "3-hop"])
    ax.set_ylim(50, 108)
    ax.set_ylabel("答案集覆盖率 AnsCov@1 (%)")
    ax.set_xlabel("MetaQA 测试跳数")
    ax.grid(axis="y", linestyle=":", color="#c9cec6", linewidth=0.7, zorder=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=8.6,
              columnspacing=1.2, handlelength=1.2)
    ax.set_title("主实验结果：各方法在 1/2/3-hop 测试集上的答案覆盖率（每跳 500 题）", fontsize=10.5, pad=26)
    save(fig, "fig_main_results.png")


# ---------------------------------------------------------------------------
def fig_risk():
    h = json.loads((RES / "hallucination_summary.json").read_text(encoding="utf-8"))
    sweep = json.loads((RES / "threshold_sweep.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) hallucination bars
    ax = axes[0]
    systems = [("full_no_calibration", "无校准"), ("full_no_evidence", "去证据"), ("full", "完整系统")]
    labels = [s[1] for s in systems]
    x = np.arange(len(systems))
    w = 0.34
    vm = [h[m]["masked"]["avg"] * 100 for m, _ in systems]
    vt = [h[m]["type"]["avg"] * 100 for m, _ in systems]
    b1 = ax.bar(x - w / 2 - 0.02, vm, width=w, color=GREEN, label="掩蔽证据", zorder=3)
    b2 = ax.bar(x + w / 2 + 0.02, vt, width=w, color=ACCENT_L, edgecolor=ACCENT, linewidth=0.8, label="类型冲突", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("幻觉率（作答比例, %）")
    ax.grid(axis="y", linestyle=":", color="#c9cec6", linewidth=0.7, zorder=0)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left", bbox_to_anchor=(0.02, 0.99))
    ax.set_title("(a) 不可答集上的幻觉率", fontsize=10, pad=8)

    # (b) risk-coverage trade-off
    ax = axes[1]
    x_cov = [s["coverage"] * 100 for s in sweep]
    ym = [s["halluc_masked"] * 100 for s in sweep]
    yt = [s["halluc_type"] * 100 for s in sweep]
    ax.plot(x_cov, ym, "-o", ms=3.2, color=GREEN, label="掩蔽证据幻觉率", lw=1.6)
    ax.plot(x_cov, yt, "-s", ms=3.2, color=ACCENT, label="类型冲突幻觉率", lw=1.6)
    # operating point threshold 0.6
    op = min(sweep, key=lambda s: abs(s["threshold"] - 0.6))
    ax.axvline(op["coverage"] * 100, color="#6b6f66", linestyle="--", lw=0.9)
    ax.scatter([op["coverage"] * 100], [op["halluc_masked"] * 100], color=GREEN, zorder=5, s=34, edgecolor="white")
    ax.scatter([op["coverage"] * 100], [op["halluc_type"] * 100], color=ACCENT, zorder=5, s=34, edgecolor="white")
    ax.annotate(f"τ={op['threshold']:.2f}\n覆盖率 {op['coverage']*100:.1f}%", xy=(op["coverage"] * 100, op["halluc_type"] * 100),
                xytext=(-78, 22), textcoords="offset points", fontsize=7.8, color=INK,
                arrowprops=dict(arrowstyle="-", color="#6b6f66", lw=0.7))
    ax.set_xlabel("可答问题答案覆盖率 (%)")
    ax.set_ylabel("不可答问题幻觉率 (%)")
    ax.set_xlim(min(x_cov) - 2, 100)
    ax.set_ylim(-2, 102)
    ax.grid(linestyle=":", color="#c9cec6", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax.set_title("(b) 拒答阈值 τ 的风险–覆盖曲线", fontsize=10, pad=8)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_risk.png")


# ---------------------------------------------------------------------------
def fig_reliability():
    data = json.loads((RES / "calibration_analysis.json").read_text(encoding="utf-8"))
    rel = data["reliability"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    for ax, key, title, color in (
        (axes[0], "raw", "(a) 校准前：原始后验置信度", "#8d9288"),
        (axes[1], "cal", "(b) 校准后：Logistic 校准置信度", ACCENT),
    ):
        bins = rel[key]
        xs = [r["conf"] for r in bins]
        ys = [r["acc"] for r in bins]
        ws = [r["count"] for r in bins]
        ax.plot([0, 1], [0, 1], "--", color="#6b6f66", lw=1.0, label="完美校准")
        ax.bar(xs, ys, width=0.075, color=color, alpha=0.85, edgecolor="white", linewidth=0.6, label="分箱准确率")
        for x_, y_, w_ in zip(xs, ys, ws):
            ax.text(x_, y_ + 0.025, str(w_), ha="center", va="bottom", fontsize=6.8, color="#3c4a41")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.06)
        ax.set_xlabel("预测置信度")
        ax.set_title(title, fontsize=10, pad=8)
        ax.grid(linestyle=":", color="#c9cec6", linewidth=0.7)
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    axes[0].set_ylabel("实际正确率")
    e = data["ece"]["overall"]
    b = data["ece"]["brier"]
    fig.text(0.5, -0.02,
             f"总体 ECE：{e['raw']:.3f} → {e['cal']:.3f}　｜　Brier：{b['raw']:.3f} → {b['cal']:.3f}　｜　1500 条样本，柱顶数字为分箱样本数",
             ha="center", fontsize=8.6, color="#3c4a41")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_reliability.png")


# ---------------------------------------------------------------------------
def fig_sensitivity():
    rows = []
    with open(RES / "sensitivity.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["value"] = float(r["value"]); r["coverage"] = float(r["coverage"])
            rows.append(r)
    params = [("len_penalty", "路径长度惩罚 λ_len", 0.35),
              ("w_terminal_bonus", "目标关系先验权重 λ_t", 0.9),
              ("w_type", "答案类型约束权重 λ_type", 1.7),
              ("hop_weight", "跳数先验权重 λ_hop", 0.8)]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    for ax, (p, title, default) in zip(axes.flat, params):
        rs = sorted([r for r in rows if r["param"] == p], key=lambda r: r["value"])
        xs = [r["value"] for r in rs]; ys = [r["coverage"] * 100 for r in rs]
        ax.plot(xs, ys, "-o", color=GREEN_D, lw=1.6, ms=5, zorder=3)
        ax.axvline(default, color=ACCENT, linestyle="--", lw=1.0)
        ax.text(default, max(ys) + 0.55, f"默认 {default}", color=ACCENT, fontsize=8, ha="center", va="bottom")
        for x_, y_ in zip(xs, ys):
            ax.text(x_, y_ + 0.35, f"{y_:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlabel("参数取值")
        ax.set_ylabel("平均 AnsCov@1 (%)")
        lo, hi = min(ys), max(ys)
        pad = max(0.6, (hi - lo) * 0.35)
        ax.set_ylim(lo - pad, hi + pad + 0.2)
        ax.grid(linestyle=":", color="#c9cec6", linewidth=0.7)
    fig.suptitle("超参数敏感性（1/2/3-hop 各 150 题，HyPath 混合搜索）", fontsize=11.2, y=1.00)
    fig.tight_layout(h_pad=1.8, w_pad=2.4)
    save(fig, "fig_sensitivity.png")


if __name__ == "__main__":
    fig_architecture()
    fig_main_results()
    fig_risk()
    fig_reliability()
    fig_sensitivity()
