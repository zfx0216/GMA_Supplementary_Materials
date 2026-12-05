"""Rebuild Figures 4–6 from the original vector figure assets without running models."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np
from PIL import Image
import pymupdf as f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original JEI Figure folder")
    parser.add_argument(
        "output", type=Path, help="Destination folder for the three PDFs"
    )
    args = parser.parse_args()
    src = args.source.resolve()
    out = args.output.resolve()
    if src == out:
        parser.error(
            "Select a separate output folder to preserve the original vector assets."
        )
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )

    def finish(figure, name):
        figure.savefig(out / (name + ".pdf"))
        plt.close(figure)

    p = f.open(src / "GMA_6.pdf")[0]
    ds = p.get_drawings()
    circles = sorted(
        [d["rect"] for d in ds if 182 < d["rect"].width < 183],
        key=lambda r: (round(r.y0 / 10), r.x0),
    )
    palette = ["#61418c", "#b3343f", "#1978ad", "#32794d"]
    orig = [(0.44, 0.19, 0.63), (0.93, 0, 0), (0, 0.69, 0.94), (0, 0.69, 0.31)]
    stats = [
        [33, 46, 11, 10],
        [36, 46, 10, 8],
        [28, 47, 17, 8],
        [19, 54, 17, 10],
        [24, 45, 22, 9],
        [30, 43, 17, 10],
    ]
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.95))
    fig.subplots_adjust(
        left=0.16, right=0.98, bottom=0.15, top=0.88, hspace=0.42, wspace=0.14
    )
    for i, (ax, r) in enumerate(zip(axes.flat, circles)):
        ax.set_aspect("equal")
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
        ax.axis("off")
        ctr = (r.tl + r.br) / 2
        for rad in [1, 0.78, 0.55, 0.32]:
            ax.add_patch(
                Circle((0, 0), rad, facecolor="none", edgecolor=".71", linewidth=0.45)
            )
        for color, oc in zip(palette, orig):
            pts = [
                (d["rect"].tl + d["rect"].br) / 2
                for d in ds
                if d["type"] == "f"
                and r.contains(d["rect"])
                and np.allclose(d["fill"], oc, atol=0.009)
            ]
            xy = np.array(
                [
                    [(v.x - ctr.x) / (r.width / 2), (ctr.y - v.y) / (r.height / 2)]
                    for v in pts
                ]
            )
            ax.scatter(*xy.T, color=color, s=0.76, linewidths=0)
        if i < 3:
            ax.set_title(["PGD", "MI-FGSM", "C&W"][i], fontsize=10, pad=3)
        for j, value in enumerate(stats[i]):
            ax.text(
                0.125 + 0.25 * j,
                -0.065,
                f"{value}%",
                ha="center",
                va="top",
                transform=ax.transAxes,
                color=palette[j],
                fontsize=8,
                fontweight="bold",
            )
    for i, (label, ks) in enumerate(
        [
            ("Untargeted", [".02", ".03", ".04", ".05"]),
            ("Targeted", [".005", ".010", ".015", ".020"]),
        ]
    ):
        pos = axes[i, 0].get_position()
        fig.text(0.012, pos.y1 - 0.022, label, weight="bold", fontsize=8)
        for j, k in enumerate(ks):
            fig.text(
                0.012, pos.y1 - 0.092 - j * 0.052, "●", color=palette[j], fontsize=7.8
            )
            fig.text(0.037, pos.y1 - 0.092 - j * 0.052, f"$k$ = 0{k}", fontsize=7.3)
    finish(fig, "GMA_6")

    p = f.open(src / "GMA_5.pdf")[0]
    ds = p.get_drawings()
    base = sorted(
        [
            d["rect"]
            for d in ds
            if d["type"] == "f" and d["fill"] and abs(d["fill"][0] - 0.847) < 0.01
        ],
        key=lambda r: (round(r.x0 / 40), r.y0),
    )
    labels = [
        ["999331 999321 999313", "998953 998946 998938", "999550 999548 999544"],
        ["996463 996459 996456", "999521 999517 999512", "999526 999525 999524"],
        ["999703 999701 999695", "999637 999636 999634", "999231 999230 999239"],
        ["998277 998271 998268", "999023 999022 999020", "998989 998988 998987"],
        ["996964 996962 996961", "997863 997845 997815", "999152 999143 999134"],
    ]
    fig, axes = plt.subplots(5, 3, figsize=(6.3, 6.65))
    fig.subplots_adjust(
        left=0.135, right=0.99, top=0.94, bottom=0.055, wspace=0.12, hspace=0.43
    )
    images = sorted(p.get_images(), key=lambda im: p.get_image_rects(im[0])[0].x0)
    for row in range(5):
        pos = axes[row, 0].get_position()
        axpic = fig.add_axes([0.005, pos.y0 + 0.020, 0.107, 0.100])
        pix = p.get_pixmap(
            clip=p.get_image_rects(images[row][0])[0], matrix=f.Matrix(2, 2)
        )
        axpic.imshow(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        axpic.axis("off")
        for col in range(3):
            ax = axes[row, col]
            r = base[row * 3 + col]
            x, y = r.x0, r.y0
            ax.set(xlim=(x - 22, x + 193), ylim=(y + 73, y - 82))
            ax.axis("off")
            for d in ds:
                b = d["rect"]
                mid = (b.tl + b.br) / 2
                if not (x - 16 < mid.x < x + 187 and y - 82 < mid.y < y + 69):
                    continue
                if d["type"] == "s" and all(it[0] == "l" for it in d["items"]):
                    for _, a, c in d["items"]:
                        ax.plot(
                            [a.x, c.x],
                            [a.y, c.y],
                            color=d["color"] or "black",
                            lw=0.52 if d["color"] != (0.0, 0.0, 0.0) else 0.42,
                            linestyle=":" if d["dashes"] != "[] 0" else "-",
                            zorder=2,
                        )
                elif d["type"] == "f" and 160 < b.width < 170 and 50 < b.height < 59:
                    pts = [it[1] for it in d["items"] if it[0] == "l"]
                    ax.add_patch(
                        Polygon([(pt.x, pt.y) for pt in pts], color="#e9e9e9", zorder=0)
                    )
                elif d["type"] == "f" and 2 < b.width < 4 and 2 < b.height < 4:
                    ax.plot(
                        mid.x, mid.y, "o", ms=1.8, color=d["fill"], mec="none", zorder=4
                    )
            ax.text(x + 35, y - 72, "SSIM", fontsize=7.6, ha="right")
            ax.annotate(
                "",
                xy=(x + 184, y),
                xytext=(x + 55, y),
                arrowprops=dict(arrowstyle="->", lw=0.55, color="#333333"),
                zorder=1,
            )
            ax.text(x + 185, y + 32, "$g$", fontsize=8)
            ax.text(x - 31, y + 78, "$m$", fontsize=8)
            v = labels[row][col].split()
            ax.text(
                0.5,
                -0.012,
                "0." + v[0],
                ha="center",
                va="top",
                transform=ax.transAxes,
                color="#a52b37",
                fontsize=8.0,
                fontweight="bold",
            )
            ax.text(
                0.5,
                -0.171,
                "0." + v[1] + "   0." + v[2],
                ha="center",
                va="top",
                transform=ax.transAxes,
                fontsize=7.3,
            )
            if row == 0:
                ax.set_title(
                    ["AlexNet   $k=0.03$", "DenseNet   $k=0.06$", "ResNet   $k=0.16$"][
                        col
                    ],
                    fontsize=8.7,
                    pad=6,
                )
    finish(fig, "GMA_5")

    fig = plt.figure(figsize=(5.16, 3.10))
    ax = fig.add_axes([0.055, 0.02, 0.915, 0.50])
    ax.axis("off")
    src4 = f.open(src / "structure.pdf")[0]
    for i, (txt, rect) in enumerate(
        [
            ("Original image $X$", f.Rect(0.89, 76.54, 85.92, 161.58)),
            ("Adversarial image $\\widehat{X}$", f.Rect(301.55, 76.54, 386.59, 161.58)),
        ]
    ):
        pict = fig.add_axes([0.055 + i * 0.285, 0.635, 0.19, 0.302])
        pix = src4.get_pixmap(clip=rect, matrix=f.Matrix(2, 2))
        pict.imshow(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        pict.axis("off")
        fig.text(0.15 + i * 0.285, 0.578, txt, ha="center", fontsize=8)
    for i, cy in enumerate([34.89, 91.87, 148.56]):
        pict = fig.add_axes([0.60 + i * 0.122, 0.660, 0.111, 0.244])
        pix = src4.get_pixmap(
            clip=f.Rect(452.13, cy, 501.7, cy + 49.6), matrix=f.Matrix(2, 2)
        )
        pict.imshow(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        pict.axis("off")
        fig.text(0.655 + i * 0.122, 0.644, "RGB"[i], ha="center", fontsize=7)
    fig.text(0.777, 0.578, "Reconstructed magnitudes", ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set(xlim=(0, 5.1), ylim=(0, 1.55))
    ax.annotate(
        "",
        (0.15, 1.47),
        (0.15, 0.15),
        arrowprops=dict(arrowstyle="->", lw=1, color="#34465b"),
    )
    ax.annotate(
        "",
        (2.13, 0.15),
        (0.15, 0.15),
        arrowprops=dict(arrowstyle="->", lw=1, color="#34465b"),
    )
    ax.plot([0.15, 1.99], [0.15, 1.12], color="#287694", lw=1.3)
    ax.text(1.67, 1.18, "$y=kx$", fontsize=9)
    ax.text(0.02, 1.34, "$y$", fontsize=10)
    ax.text(2.17, 0.045, "$x$", fontsize=10)
    ax.text(0.05, 0.035, "0", fontsize=7.5)
    v = np.array([1.07, 1.23])
    o = np.array([0.15, 0.15])
    u = np.array([1, 0.97 / 1.84])
    q = o + np.dot(v - o, u) / np.dot(u, u) * u
    ax.plot([v[0], q[0]], [v[1], q[1]], ls="--", color=".42", lw=0.8)
    ax.plot([o[0], q[0]], [o[1], q[1]], lw=2.6, color="#287694")
    ax.plot(*v, "o", ms=4, color="#80395d")
    ax.plot(*q, "o", ms=3, color="#287694")
    ax.text(0.63, 1.39, "$(x_e,y_e)$", fontsize=9)
    ax.text(2.42, 1.27, "Joint projection", weight="bold", fontsize=9)
    ax.text(2.42, 0.99, r"$\Gamma_e=(x_e+k y_e)^2/(1+k^2)$", fontsize=9)
    ax.text(2.42, 0.60, "Optional foreground mask", weight="bold", fontsize=9)
    ax.text(
        2.42, 0.31, r"$\widetilde{\Gamma}_e=\Gamma_e+C\,M_{\rm obj}(e)$", fontsize=9
    )
    finish(fig, "structure")


if __name__ == "__main__":
    main()
