"""New figures drawn from the computed curves and numerical readings."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

INK = "#152d42"
BLUE = "#1664a8"
TEAL = "#008171"
RUST = "#b6441a"
MUTED = "#475d70"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9cafbc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.axisbelow": True,
        "grid.color": "#e3e9ed",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    }
)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"{name}.{ext}",
            dpi=170,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.18,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def label(fig, title, subtitle):
    fig.text(0.055, 0.975, title, size=17, weight="bold", va="top")
    fig.text(0.055, 0.90, subtitle, color=MUTED, size=10.5, va="top")


def ratio_axis(ax):
    ax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel=r"$t_1/t_2$")
    ax.grid(axis="y")


def draw_curves(grids, checks, mode, out):
    cal = mode == "calibrate"
    fig, axs = plt.subplots(
        2, 3, figsize=(12.5, 6.25), sharex="col", gridspec_kw={"height_ratios": [3.1, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.735, bottom=0.19, wspace=0.32, hspace=0.23)
    label(
        fig,
        "Three-time density correlations",
        "Tree-level reconstruction of the black curves in arXiv:2612.39659v1  "
        + (
            "·  Transport calibrated separately for each panel"
            if cal
            else "·  Supplied transport coefficients"
        ),
    )
    for j, (key, title, color, scale) in enumerate(
        [
            ("2a", "2a    Thermal  ·  Dipole", BLUE, 100),
            ("2b", "2b    Skewed  ·  Dipole", TEAL, 1000),
            ("3", "3    Skewed  ·  Quadrupole", RUST, 100),
        ]
    ):
        ax, diff = axs[:, j]
        ax.set_title(title, loc="left", color=color)
        line = grids[grids.panel == key]
        points = checks[checks.panel == key]
        ax.plot(line.ratio, scale * line.prediction, lw=2.2, color=color)
        power = "1/3" if key == "3" else "1/2"
        ax.set_ylabel(r"$10^{" + str(int(np.log10(scale))) + r"}\,\bar{t}^{" + power + r"}c_3$")
        ax.grid(axis="y")
        diff.axhline(0, color="#9cafbc", lw=0.8)
        for fit, group in points.groupby("used_for_fit"):
            for axis, value in [
                (ax, group.ordinate * scale),
                (diff, group.error * {"2a": 30600, "2b": 66200, "3": 4365}[key]),
            ]:
                axis.scatter(
                    group.ratio,
                    value,
                    marker="D" if fit else "o",
                    s=15,
                    ec=INK,
                    fc=INK if fit else "white",
                    lw=0.85,
                    zorder=4,
                )
        ratio_axis(diff)
        if cal:
            diff.set_ylim(-1.1, 1.1)
            extent = max(
                abs(diff.collections[i].get_offsets()[:, 1]).max()
                for i in range(len(diff.collections))
            )
            if extent > 1:
                diff.set_ylim(-extent * 1.15, extent * 1.15)
        if j == 0:
            diff.set_ylabel("Error (px)")
    legend = [
        Line2D([], [], color=MUTED, lw=2.2, label="sft-wick trees + continuum integral"),
        Line2D(
            [],
            [],
            color=INK,
            mfc="white",
            marker="o",
            ls="none",
            label="Digitized theory points" + (" outside fit" if cal else ""),
        ),
    ]
    if cal:
        legend.append(Line2D([], [], color=INK, marker="D", ls="none", label="Calibration points"))
    fig.legend(
        handles=legend, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.52, 0.046)
    )
    fig.text(
        0.5,
        0.01,
        "Error = calculation minus line reading in source pixels.  "
        "The original black stroke is about 7 px wide.  No simulation data are fitted.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    save(fig, out, "three_time")


def draw_transfer(t, mode, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.76, bottom=0.17)
    cal = mode == "calibrate"
    if cal:
        label(
            fig,
            "Do the thermal parameters predict the skewed curve?",
            "Fig. 2b  ·  Carry the transport coefficients from 2a into the skewed initial state",
        )
    else:
        label(
            fig,
            "Skewed initial state with shared transport",
            "Fig. 2b  ·  Both dipole panels use the supplied coefficients",
        )
    ax.plot(
        t.ratio,
        t.with_2a_transport * 1000,
        color=RUST,
        lw=2.3,
        label="Using 2a coefficients" if cal else "Shared inputs",
    )
    if cal:
        ax.plot(t.ratio, t.prediction * 1000, color=TEAL, lw=2.3, label="Separate 2b calibration")
    ax.scatter(
        t.ratio,
        t.ordinate * 1000,
        s=20,
        ec=INK,
        fc="white",
        lw=0.9,
        label="2b black line",
        zorder=4,
    )
    ratio_axis(ax)
    ax.set_ylabel(r"$10^3\,\bar{t}^{1/2} c_3$")
    ax.legend(
        loc="center" if cal else "best",
        fontsize=10,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
    )
    save(fig, out, "transfer")


def draw_tails(tails, out):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.55), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.735, bottom=0.22, wspace=0.13)
    label(
        fig,
        "Late-time decay of connected cumulants",
        "Fig. 1  ·  Approximate marker readings with fixed hydrodynamic slopes",
    )
    for j, ax in enumerate(axs):
        m = j + 1
        ax.set_title(["Dipole   /   z = 4", "Quadrupole   /   z = 6"][j], loc="left")
        ax.set(xscale="log", yscale="log", xlabel=r"Time  $t$")
        ax.grid(axis="y")
        for (k, group), c in zip(tails[tails.m == m].groupby("order"), [BLUE, RUST, TEAL]):
            ax.plot(group.time, group.guide, color=c, lw=1.55, ls="--")
            ax.scatter(
                group.time,
                group.marker,
                ec=c,
                fc="white",
                lw=1.15,
                s=19,
                label=rf"$|c_{k}|$",
                zorder=3,
            )
    axs[0].set_ylabel(r"$|c_k(t)|$")
    axs[1].legend(loc="upper right", ncol=3, handletextpad=0.1, columnspacing=0.75)
    fig.text(
        0.5,
        0.05,
        r"Dashed guides use $t^{-(k-1)/z}$ with an amplitude set by "
        r"markers at $t\geq 10^3$.  Marker positions were read from the paper.",
        ha="center",
        color=MUTED,
        fontsize=9.5,
    )
    save(fig, out, "decay")
