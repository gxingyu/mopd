"""Plot pre-update sampled policy drift for the nine Qwen3 U256 runs."""

import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[3] / "logs/qwen3/stage2"
OUT = BASE / "extended/kl"
DOMAINS = ("math", "code", "if")
GROUPS = [2**i for i in range(9)]
NAVY, BLUE, TEAL, ORANGE, PURPLE = "#142E48", "#185BA3", "#007D73", "#C2541F", "#8261AA"
MUTED = "#4D6579"
NAMES = {"all": "总体", "math": "数学", "code": "代码", "if": "指令遵循"}
COLORS = {"all": NAVY, "math": BLUE, "code": ORANGE, "if": TEAL}


def read_run(r, ref):
    records = [
        json.loads(line)
        for line in (BASE / f"r{r}/metrics.jsonl").read_text().splitlines()
    ]
    assert [m["step"] for m in records] == list(range(1, 256 // r + 1))
    assert ref["updates"] == len(records) * r == 256
    rows = []
    for b, record in enumerate(records):
        m = record["data"]
        for e in range(r):
            row = dict(R=r, batch=b + 1, update=b * r + e + 1, reuse_round=e + 1)
            total = count = 0
            for d in DOMAINS:
                prefix = f"stale_diag/{d}/epoch_{e}/"
                n = m[prefix + "valid_tokens"]
                assert n >= 0 and n == m[f"stale_diag/{d}/epoch_0/valid_tokens"]
                row[d + "_tokens"] = n
                row[d] = m[prefix + "ppo_kl"] if n else np.nan
                if n:
                    count += n
                    total += n * row[d]
            assert count > 0 and np.isfinite(total)
            row.update(all_tokens=count, all=total / count)
            rows.append(row)
    df = pd.DataFrame(rows)
    assert (df.loc[df.reuse_round == 1, "all"] == 0).all()
    # Compare every domain and epoch to the independent stage2_summary aggregation.
    means = pd.DataFrame(index=range(1, r + 1))
    for d in NAMES:
        n = df[d + "_tokens"]
        den = n.groupby(df.reuse_round).sum()
        means[d] = (n * df[d]).groupby(df.reuse_round).sum() / den
        if d in DOMAINS:
            assert (den == ref["tokens"][d]).all()
            np.testing.assert_allclose(
                means[d], [x["ppo_kl"] for x in ref["by_epoch"][d]], atol=1e-12, rtol=0
            )
    return df, means


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", pad=12, fontsize=13)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE4EC", lw=0.8)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel(xlabel, labelpad=9)
    ax.set_ylabel("采样 KL（nat/token）", labelpad=8)
    ax.margins(x=0.015, y=0.08)


def overview(frames, means):
    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.082,
        right=0.972,
        top=0.827,
        bottom=0.132,
        hspace=0.57,
        wspace=0.245,
        height_ratios=[1.18, 1],
    )
    ax = fig.add_subplot(gs[0, :])
    fig.text(0.04, 0.94, "Qwen3  |  同批更新越多，策略漂移总体越大", fontsize=20)
    fig.text(
        0.04,
        0.895,
        "每组共 256 次更新，所有点均在更新前测量。虚线表示换批，此时 KL 的参照切换为新一批的采样策略。",
        fontsize=11.5,
        color=MUTED,
    )
    style(ax, "01    连续训练中的漂移", "全程更新序号")
    for r, c in [(32, PURPLE), (64, BLUE), (128, TEAL), (256, ORANGE)]:
        df = frames[r]
        for b, g in df.groupby("batch"):
            ax.plot(
                g["update"],
                g["all"],
                lw=2.25,
                color=c,
                label=f"R{r}" if b == 1 else None,
            )
            if b > 1:
                ax.plot(
                    [g["update"].iloc[0] - 1, g["update"].iloc[0]],
                    [df["all"].iloc[g.index[0] - 1], 0],
                    ls=(0, (2, 3)),
                    lw=1,
                    color=c,
                    alpha=0.7,
                )
    ax.legend(
        ncol=4,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        borderaxespad=0,
        columnspacing=1.4,
    )
    ax.set_xticks([1, 32, 64, 96, 128, 160, 192, 224, 256])
    ax.set_ylim(-0.006, 0.33)
    ax.set_yticks(np.arange(0, 0.31, 0.05))
    s = frames[256]["all"]
    peak = s.idxmax() + 1
    ax.scatter(peak, s.max(), s=35, color=ORANGE, zorder=4)
    ax.annotate(
        f"R256 峰值  {s.max():.4f}  ·  第 {peak} 次更新前",
        xy=(peak, s.max()),
        xytext=(132, 0.313),
        va="center",
        color=ORANGE,
        arrowprops=dict(arrowstyle="-", color=ORANGE),
    )
    ax = fig.add_subplot(gs[1, 0])
    style(ax, "02    九组各批末轮的加权平均", "每批使用次数 R（含首次）")
    vals = [means[r]["all"].iloc[-1] for r in GROUPS]
    ax.plot(range(9), vals, color=BLUE, lw=2.3, marker="o", ms=6)
    for i, v in enumerate(vals):
        ax.annotate(
            "0" if i == 0 else f"{v:.5f}" if i <= 2 else f"{v:.4f}",
            (i, v),
            xytext=(-10 if i == 6 else 0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=BLUE,
        )
    ax.set_xticks(range(9), GROUPS)
    ax.set_xlim(-0.35, 8.44)
    ax.set_ylim(-0.009, 0.35)
    ax.set_yticks(np.arange(0, 0.31, 0.05))
    ax = fig.add_subplot(gs[1, 1])
    style(ax, "03    R256 同一批轨迹的分域变化", "本批更新序号")
    for d in ("code", "math", "if"):
        y = means[256][d]
        ax.plot(y.index, y, color=COLORS[d], lw=2.3)
        ax.text(
            262,
            y.iloc[-1],
            f"{NAMES[d]} {y.iloc[-1]:.3f}",
            va="center",
            color=COLORS[d],
            fontsize=10,
        )
    ax.set_xticks([1, 32, 64, 96, 128, 160, 192, 224, 256])
    ax.set_xlim(-3, 332)
    ax.set_ylim(-0.02, 1)
    fig.text(
        0.04,
        0.036,
        "KL 取有效回复 token 上 log p旧 − log p当前 的样本均值。各组按有效 token 数加权，缺域批不参与该域均值。R1 每批只有一次更新，观测值恒为 0。",
        fontsize=10,
        color=MUTED,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"kl_drift.{ext}", dpi=150)
    plt.close(fig)


def details(frames, means):
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Qwen3 U256 | 策略漂移</title><style>body{max-width:1100px;margin:3% auto;padding:0 3%;color:#142e48;font:16px/1.6 sans-serif}
    details{border-top:1px solid #dae4ec;padding:10px 0}summary{cursor:pointer;font-weight:bold}img{width:100%}</style>
    <h1>Qwen3 U256 · 逐组查看策略漂移</h1><p>点击组名展开或收起，可同时展开多组。左图按训练时间排列，右图按批内轮次对齐并按有效 token 数加权。纵轴自适应，比较时请留意刻度。</p>
    <p>每个点均在更新前测量，参照为本批采样策略。采样 KL 是有效回复上 log p旧 − log p当前 的均值，单位为 nat/token。有限样本估计可能出现负值。缺域批不参与该域均值。</p>"""
    for r in GROUPS[::-1]:
        f, m = frames[r], means[r]
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.75))
        fig.subplots_adjust(left=0.088, right=0.976, bottom=0.19, top=0.8, wspace=0.265)
        style(a, f"R{r}   全程更新前的总体漂移", "全程更新序号")
        a.plot(f["update"], f["all"], color=NAVY, lw=1.55)
        a.set_xticks([1, 32, 64, 96, 128, 160, 192, 224, 256])
        style(b, "批内漂移", "本批更新序号")
        for d in NAMES:
            b.plot(
                m.index,
                m[d],
                color=COLORS[d],
                label=NAMES[d],
                lw=2,
                marker="o" if r <= 8 else None,
            )
        b.legend(
            frameon=False,
            ncol=4,
            fontsize=9,
            loc="lower right",
            bbox_to_anchor=(1, 1.015),
            borderaxespad=0,
            columnspacing=0.9,
            handlelength=1.3,
        )
        b.set_xticks([1] + list(range(max(2, r // 8), r + 1, max(1, r // 8))))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=128)
        plt.close(fig)
        png = base64.b64encode(buf.getvalue()).decode()
        opened = " open" if r == 256 else ""
        html += f'<details{opened}><summary>R{r}　·　{256 // r} 批　·　末轮均值 {m["all"].iloc[-1]:.6f}</summary><img alt="R{r} 全程与批内 KL 曲线" src="data:image/png;base64,{png}"></details>'
    (OUT / "explore.html").write_text(html + "</html>")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ref = json.loads((OUT.parent / "summary.json").read_text())["training"]
    frames, means = {}, {}
    for r in GROUPS:
        frames[r], means[r] = read_run(r, ref[f"r{r}"])
    all_rows = pd.concat(frames.values(), ignore_index=True)
    changes = all_rows.groupby(["R", "batch"])["all"].diff().dropna()
    print(
        "observations",
        len(all_rows),
        "within batch rises",
        sum(changes > 0),
        "/",
        len(changes),
    )
    print(
        "R256 peak",
        frames[256]["all"].max(),
        "before update",
        frames[256]["all"].idxmax() + 1,
    )
    print(pd.DataFrame({r: m.iloc[-1] for r, m in means.items()}).T)
    all_rows.to_csv(OUT / "updates.csv", index=False)
    pd.concat(means, names=["R", "reuse_round"]).to_csv(OUT / "by_round.csv")
    plt.rcParams.update(
        {
            "font.family": "WenQuanYi Micro Hei",
            "font.size": 10.5,
            "axes.unicode_minus": False,
            "text.color": NAVY,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            **{
                f"axes.spines.{side}": False
                for side in ("left", "right", "top", "bottom")
            },
        }
    )
    overview(frames, means)
    details(frames, means)


if __name__ == "__main__":
    main()
