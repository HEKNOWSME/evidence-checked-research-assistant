"""Draw the pipeline diagram used in the README, report and slides:  python -m docs.figures"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ra.config import ROOT  # noqa: E402

INK, INK2, BOX, EDGE, RED = "#191919", "#666666", "#eaf2fd", "#257de0", "#dc3c3d"


def box(ax, x, y, w, h, title, sub="", fill=BOX):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=EDGE, lw=1.4))
    ax.text(x, y + (0.1 if sub else 0), title, ha="center", va="center", fontsize=11, color=INK, weight="bold")
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=8.5, color=INK2)


def arrow(ax, a, b, color=INK2, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def pipeline(path):
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    y = 1.6
    box(ax, 0.65, y, 1.05, 0.6, "Question", fill="white")
    box(ax, 2.2, y, 1.55, 0.8, "Memory", "SQLite: seen before?", fill="#f3f3f3")
    box(ax, 3.95, y, 1.6, 0.8, "Search", "LLM picks queries\n(tool call to arXiv)")
    box(ax, 5.8, y, 1.6, 0.8, "Reader", "hybrid search +\ncompression, claims")
    box(ax, 7.65, y, 1.6, 0.8, "Verifier", "checks each claim\nagainst its quote")
    box(ax, 9.5, y, 1.6, 0.8, "Writer", "answer + references\nbuilt by code")
    box(ax, 11.25, y, 1.05, 0.6, "Answer", fill="white")
    for a, b in [(1.18, 1.42), (2.98, 3.15), (4.75, 5.0), (6.6, 6.85), (8.45, 8.7), (10.3, 10.72)]:
        arrow(ax, (a, y), (b, y))
    # retry loop
    arrow(ax, (7.65, y + 0.42), (3.95, y + 0.42), color=RED, rad=0.35, ls="--")
    ax.text(5.8, 2.85, "too many unsupported claims: search again (max 2 retries)",
            ha="center", fontsize=9, color=RED)
    # memory hit
    arrow(ax, (2.2, y - 0.42), (11.25, y - 0.32), color=INK2, rad=0.1, ls=":")
    ax.text(6.7, 0.4,"seen before: answer from memory, no API calls", ha="center", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = ROOT / "docs" / "pipeline.png"
    pipeline(out)
    print(out)
