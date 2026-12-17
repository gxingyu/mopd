"""Build the local comparison figure from paired evaluation summaries."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("logs/p2")
PAIRS = [
    ("ep4_vs_ep1", "G1   ep4 − ep1"),
    ("g2_vs_ep4", "G2   CISPO − ep4"),
    ("g3_vs_ep4", "G3   IF 限次 − ep4"),
    ("g4_vs_ep4", "G4   联合 − ep4"),
]
METRICS = [
    ("if", "IFEval", "严格整题通过率   ·   541 题"),
    ("math", "AIME 24 / 25", "平均准确率   ·   60 题 × 8 次"),
    ("code", "LiveCodeBench v5 / v6", "pass@1   ·   342 题"),
]


def main():
    data = [json.loads((ROOT / f"{key}.json").read_text()) for key, _ in PAIRS]
    plt.rcParams.update(
        {
            "font.family": ["WenQuanYi Micro Hei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )
    ink, muted, grid = "#142F47", "#4B647A", "#E2EAF0"
    bound = max(abs(n) for row in data for k, _, _ in METRICS for n in row[k]["ci95"])
    limit = max(10, int(np.ceil((bound + 0.2) / 5)) * 5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.35))
    fig.subplots_adjust(left=0.193, right=0.97, bottom=0.20, top=0.71, wspace=0.16)
    fig.text(
        0.044,
        0.907,
        "多教师蒸馏   /   三科准确率的配对变化",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.044,
        0.842,
        "每组训练 24 步，回复上限 4096。点为准确率差值，线段为按题配对抽样的 95% 区间。正值表示左侧模型得分更高。",
        fontsize=12,
        color=muted,
    )
    for i, (ax, (key, title, caption)) in enumerate(zip(axes, METRICS, strict=True)):
        ax.text(
            0.5,
            1.09,
            title,
            ha="center",
            fontsize=13,
            weight="bold",
            transform=ax.transAxes,
            color=ink,
        )
        ax.text(
            0.5,
            1.019,
            caption,
            ha="center",
            fontsize=10.5,
            transform=ax.transAxes,
            color=muted,
        )
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-0.48, 3.55)
        ax.set_xticks(np.linspace(-limit, limit, 5))
        ax.tick_params(length=0, labelsize=10, colors=muted)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=grid, linewidth=0.7)
        ax.axvline(0, color="#8CA0B1", lw=1.1)
        for j, (row, (_, label)) in enumerate(zip(data, PAIRS, strict=True)):
            y = 3 - j
            if i == 0:
                ax.text(
                    -1.07 * limit,
                    y + 0.02,
                    label,
                    ha="right",
                    va="center",
                    fontsize=12,
                    color=ink,
                )
            delta = row[key]["delta_pp"]
            low, high = row[key]["ci95"]
            color = "#047B6D" if low > 0 else ("#B3462A" if high < 0 else "#41678E")
            ax.hlines(y - 0.075, low, high, color=color, lw=2)
            ax.scatter(
                delta,
                y - 0.075,
                s=68,
                c=color,
                edgecolors="white",
                linewidth=1,
                zorder=4,
            )
            ax.text(
                delta,
                y + 0.085,
                f"{delta:+.2f}",
                color=color,
                fontsize=11.5,
                weight="bold",
                ha="center",
            )
            ax.axhline(y - 0.46, color=grid, lw=0.8)
    fig.text(0.58, 0.107, "差值（百分点）", color=ink, fontsize=11.5, ha="center")
    fig.text(
        0.044,
        0.039,
        "第一行比较复用轮数，后三行均以四轮 vanilla 为基准。单次训练，区间未校正多重比较。",
        fontsize=10.5,
        color=muted,
    )
    fig.savefig(ROOT / "paired.png", dpi=155)
    fig.savefig(ROOT / "paired.pdf")


if __name__ == "__main__":
    main()
