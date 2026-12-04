"""从锚点评估长表绘制两个模型的 α 灵敏度及 Gabor 对照。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(results, output):
    rows = pd.read_csv(results)
    conditions = rows["run_label"].drop_duplicates().tolist()
    labels = [label.replace("干净样本", "Clean").replace("ε=", "") for label in conditions]
    models = {"resnet18": "ResNet-18", "vgg16": "VGG-16"}
    alphas = sorted(rows["alpha"].unique())
    blocks = []
    for model in models:
        subset = rows.loc[rows["model"] == model]
        scores = subset.pivot(index="run_label", columns="alpha", values="corrected_top1_pct")
        scores = scores.reindex(index=conditions, columns=alphas)
        anchor = subset.groupby("run_label")["anchor_top1_pct"]
        if not anchor.nunique().eq(1).all():
            raise ValueError(f"Inconsistent Gabor scores for {model}")
        scores["Gabor"] = anchor.first()
        if scores.isna().any().any():
            raise ValueError(f"Incomplete sweep for {model}")
        blocks.append(scores.to_numpy())

    values = np.column_stack(blocks)
    width = len(alphas) + 1
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.13, top=0.82)
    ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if value >= 65 else "#152235")
    ax.set_yticks(range(len(labels)), labels)
    ticks = [f"{a:g}" for a in alphas] + ["Gabor"]
    ax.set_xticks(range(values.shape[1]), ticks * len(models))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=9, pad=4)
    for index, name in enumerate(models.values()):
        ax.text((index + 0.5) / len(models), 1.13, name, transform=ax.transAxes,
                ha="center", weight="bold", fontsize=12)
        ax.axvline((index + 1) * width - 1.5, color="white", linewidth=1.5)
    ax.axvline(width - 0.5, color="white", linewidth=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for tick in ax.get_xticklabels():
        if tick.get_text() == "0.75":
            tick.set_fontweight("bold")
    count = rows["images"].unique()
    sample_note = f"   |   {count[0]:,} queries per condition" if len(count) == 1 else ""
    fig.text(0.13, 0.05, "Single-image Top-1 (%)   |   Column = prototype weight α or Gabor-only retrieval"
             + sample_note, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    figures = Path(__file__).resolve().parents[1] / "docs" / "figures"
    parser.add_argument("results", nargs="?", type=Path, default=figures / "data/anchor_sensitivity.csv",
                        help="评估生成的 *_results.csv，默认使用随图数据")
    parser.add_argument("--output", type=Path, default=figures / "anchor_sensitivity", help="输出文件前缀")
    args = parser.parse_args()
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "prDefense-anchor", "font.family": "DejaVu Sans"})
    plot(args.results, args.output)
