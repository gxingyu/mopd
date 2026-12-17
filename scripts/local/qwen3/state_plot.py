"""Summary figure for the Qwen3 frozen-state retrieval experiment."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from state_data import BASE, DOM

NAVY, BLUE, TEAL, RUST, GRAY = "#163048", "#185FA4", "#008173", "#C44D24", "#506579"
labels = ["数学", "代码", "IF"]
sizes = [16, 32, 64, 128]


def line_axes(ax, title):
    ax.set_title(title, loc="left", pad=12, color=NAVY, fontsize=14)
    ax.set_xticks(range(4), [str(i) for i in sizes])
    ax.set_xlabel("状态库中的总回复数", color=GRAY)
    ax.tick_params(length=0, pad=7, colors=GRAY)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DEE6EC", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.22, 3.22)


def main():
    plt.rcParams.update(
        {
            "font.family": "WenQuanYi Micro Hei",
            "font.size": 11,
            "axes.unicode_minus": False,
            "text.color": NAVY,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.7))
    fig.subplots_adjust(
        left=0.068, right=0.956, wspace=0.22, bottom=0.125, top=0.825, hspace=0.55
    )
    fig.text(
        0.045, 0.938, "Qwen3    |    16 条轨迹对未见题的高分歧状态覆盖有限", fontsize=21
    )
    fig.text(
        0.045,
        0.892,
        "初始学生独立采样   /   建库 128 题   /   未见探针 192 题   /   全程零更新",
        color=GRAY,
        fontsize=12,
    )
    cov = pd.read_csv(BASE / "coverage.csv")
    ax = axes[0, 0]
    line_axes(ax, "A    高分歧位置的平均最近邻余弦")
    for d, color, label in zip(DOM, [BLUE, RUST, TEAL], labels, strict=True):
        g = cov[(cov.method == "high") & (cov.domain == d)]
        ax.plot(range(4), g["mean"], "o-", lw=2.3, color=color, label=label)
    ax.set_ylim(0.55, 0.82)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax = axes[0, 1]
    line_axes(ax, "B    余弦达到 0.95 的探针位置占比（%）")
    for key, label, color in [
        ("uniform", "等距位置", BLUE),
        ("high", "高分歧", RUST),
        ("filtered", "高分歧过滤后", TEAL),
    ]:
        g = cov[cov.method == key].groupby("size").c95.mean() * 100
        ax.plot(range(4), g, "o-", lw=2.3, color=color, label=label)
    ax.set_ylim(-0.35, 9.8)
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1, 0]
    line_axes(ax, "C    过滤后，近邻比随机对照多同向多少（百分点）")
    ax.axhline(0, color=GRAY, lw=1)
    df = pd.read_csv(BASE / "sensitivity.csv")
    for key, label, col, offset in [
        ("all", "各库可匹配位置", BLUE, -0.055),
        ("common", "共同 823 个位置", RUST, 0.055),
    ]:
        s = df[df.scope == key]
        ax.errorbar(
            np.arange(4) + offset,
            s.delta * 100,
            yerr=[(s.delta - s.low) * 100, (s.high - s.delta) * 100],
            fmt="o",
            color=col,
            capsize=4,
            label=label,
            lw=2,
        )
    ax.set_ylim(-8, 12)
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1, 1]
    ax.set_title(
        "D    128 条库的跨题最近邻余弦（每条取 8 个位置）",
        loc="left",
        pad=12,
        fontsize=14,
        color=NAVY,
    )
    m = pd.read_csv(BASE / "matrix.csv")
    v = (
        m[(m["size"] == 128) & (m.encoder == m.domain)]
        .pivot(index="domain", columns="target", values="mean")
        .loc[list(DOM), list(DOM)]
        .to_numpy()
    )
    ax.imshow(v, cmap="Blues", vmin=0.46, vmax=0.76, aspect="auto")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.tick_params(length=0, pad=6, colors=GRAY)
    ax.set_xlabel("候选域", color=GRAY)
    ax.set_ylabel("探针域", color=GRAY)
    ax.spines[:].set_visible(False)
    for (i, j), val in np.ndenumerate(v):
        ax.text(
            j,
            i,
            f"{val:.3f}",
            color="white" if val > 0.63 else NAVY,
            fontsize=14,
            ha="center",
            va="center",
        )
    fig.text(
        0.045,
        0.031,
        "A、B 在同域全部有效位置检索。C 按题配对重采样 20,000 次，竖线为 95% 区间。D 每行使用探针域教师编码两侧，候选数随域变化。",
        fontsize=10,
        color=GRAY,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(BASE / f"state_similarity.{ext}", dpi=152)


if __name__ == "__main__":
    main()
