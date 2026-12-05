"""Render Figure 7 from percentages reported in the manuscript. Python 3, Matplotlib."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
METHODS = ("Clean only", "MI-FGSM", "PGD", "PGD + GMA")
COLORS = ("#555b61", "#2e77aa", "#c3771e", "#823663")
MARKERS = ("o", "s", "^", "D")
STYLES = (":", "--", "-.", "-")


def make_figure(data_path):
    with data_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.105, top=0.87, wspace=0.13, hspace=0.38
    )
    for index, ax in enumerate(axes.flat):
        model = ("AlexNet", "ResNet", "DenseNet")[index // 2]
        dataset = ("CIFAR-10", "RSCD")[index % 2]
        ax.set_title(f"{model} · {dataset}", fontsize=10)
        for method, color, marker, style in zip(METHODS, COLORS, MARKERS, STYLES):
            (record,) = [
                r
                for r in rows
                if (r["architecture"], r["dataset"], r["training"])
                == (model, dataset, method)
            ]
            accuracy = [float(record[f"severity_{i}"]) for i in range(1, 6)]
            ax.plot(
                range(1, 6),
                accuracy,
                color=color,
                marker=marker,
                markersize=3.5,
                markerfacecolor="white",
                markeredgewidth=0.85,
                ls=style,
                lw=1.15,
            )
            ax.plot(
                0,
                float(record["clean"]),
                color=color,
                marker=marker,
                markersize=3.5,
                markerfacecolor="white",
                markeredgewidth=0.85,
            )
        ax.axvline(0.5, color="#c7cacf", lw=0.7)
        ax.set(
            ylim=(63.8, 92),
            xlim=(-0.35, 5.25),
            xticks=range(6),
            xticklabels=["Clean", "1", "2", "3", "4", "5"],
        )
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.tick_params(labelsize=8, length=2)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Top-1 accuracy (%)", x=0.015, fontsize=10)
    fig.supxlabel("Test condition and corruption severity", y=0.025, fontsize=10)
    handles = [
        Line2D(
            [],
            [],
            color=c,
            ls=s,
            marker=m,
            markersize=4,
            markerfacecolor="white",
            label=n,
        )
        for c, s, m, n in zip(COLORS, STYLES, MARKERS, METHODS)
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        frameon=False,
        fontsize=8.5,
    )
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    make_figure(HERE / "figure7.csv").savefig(HERE / "adv_train.pdf")
