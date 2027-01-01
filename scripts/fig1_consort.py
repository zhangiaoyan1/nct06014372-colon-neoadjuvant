#!/usr/bin/env python3
"""Figure 1: CONSORT patient disposition diagram."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon

from plot_utils import FigureCanvas, apply_rcparams, save_figure

ROOT = Path(__file__).resolve().parents[1]


def build_figure1(consort_csv: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#1E293B", lw=0.65)
    df = pd.read_csv(consort_csv)
    counts = {(str(r["step"]).strip(), str(r["cohort"]).strip()): int(r["n"]) for _, r in df.iterrows()}

    n_enrolled = counts[("Enrolled", "All")]
    n_withdrawn = counts[("Withdrawn", "B")]
    n_mitt = counts[("mITT analysis population", "All")]
    n_a = counts[("mITT cohort", "A")]
    n_b = counts[("mITT cohort", "B")]
    n_a_comp = counts[("Completed four cycles", "A")]
    n_a_surg = counts[("Underwent surgery", "A")]
    n_a_ww = counts[("W&W", "A")]
    n_b_comp = counts[("Completed four cycles", "B")]
    n_b_early = counts[("Ended neoadjuvant treatment early", "B")]
    n_b_pers = counts[("Personal reasons (subset of early ending)", "B")]
    n_b_surg = counts[("Underwent surgery", "B")]

    w_mm, h_mm = 136.0, 149.0
    cvs = FigureCanvas(w_mm, h_mm)
    ax = cvs.fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, w_mm)
    ax.set_ylim(h_mm, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    lw = 0.65
    fs = 7.4
    line_h = 3.85

    def box(x: float, y: float, w: float, h: float, lines: list[tuple[float, str]]) -> None:
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor="#000000", linewidth=lw, zorder=4))
        y0 = y + 0.5 * (h - (len(lines) - 1) * line_h)
        for i, (indent, text) in enumerate(lines):
            ax.text(x + 2.5 + indent, y0 + i * line_h, text, ha="left", va="center", fontsize=fs, color="#000000", zorder=5)

    def arrowhead(tx: float, ty: float, direction: str = "down") -> None:
        ln, hw = 1.65, 0.85
        if direction == "down":
            pts = [(tx, ty), (tx - hw, ty - ln), (tx + hw, ty - ln)]
        elif direction == "right":
            pts = [(tx, ty), (tx - ln, ty - hw), (tx - ln, ty + hw)]
        elif direction == "left":
            pts = [(tx, ty), (tx + ln, ty - hw), (tx + ln, ty + hw)]
        else:
            raise ValueError(direction)
        ax.add_patch(Polygon(pts, closed=True, facecolor="#000000", edgecolor="#000000", linewidth=0.2, zorder=6))

    def segment(pts: list[tuple[float, float]], dashed: bool = False) -> None:
        xs, ys = zip(*pts)
        ls = (0, (3.0, 1.9)) if dashed else "-"
        ax.plot(xs, ys, color="#000000", linewidth=lw, linestyle=ls, solid_capstyle="butt", dash_capstyle="butt", zorder=3)

    def arrow_down(x: float, y0: float, y1: float, dashed: bool = False) -> None:
        segment([(x, y0), (x, y1 - 1.35)], dashed=dashed)
        arrowhead(x, y1, "down")

    def arrow_right(x0: float, x1: float, y: float, dashed: bool = False) -> None:
        segment([(x0, y), (x1 - 1.35, y)], dashed=dashed)
        arrowhead(x1, y, "right")

    def arrow_left(x0: float, x1: float, y: float, dashed: bool = False) -> None:
        segment([(x0, y), (x1 + 1.35, y)], dashed=dashed)
        arrowhead(x1, y, "left")

    x_top = 38.0
    box(21.0, 5.6, 36.0, 8.2, [(0.0, f"{n_enrolled} patients enrolled")])

    arrow_down(x_top, 13.8, 34.0)
    arrow_right(x_top, 46.5, 23.6)
    box(46.5, 17.5, 49.0, 12.2, [
        (0.0, f"{n_withdrawn} withdrew before receiving"),
        (2.4, "study treatment (cohort B)"),
    ])

    box(21.0, 34.0, 47.0, 10.8, [
        (0.0, f"{n_mitt} included in modified"),
        (2.4, "intention-to-treat population"),
    ])

    x_a, x_b = 16.5, 80.5
    w_a, w_b = 40.5, 42.5

    segment([(x_top, 44.8), (x_top, 50.2)])
    segment([(x_a, 50.2), (x_b, 50.2)])
    arrow_down(x_a, 50.2, 55.4)
    arrow_down(x_b, 50.2, 55.4)

    box(5.2, 55.4, w_a, 14.2, [
        (0.0, f"{n_a} assigned to cohort A"),
        (2.4, "(dMMR: envafolimab"),
        (2.4, "monotherapy)"),
    ])
    box(69.2, 55.4, w_b, 14.2, [
        (0.0, f"{n_b} assigned to cohort B"),
        (2.4, "(pMMR: envafolimab"),
        (2.4, "plus CAPEOX)"),
    ])

    arrow_down(x_a, 69.6, 91.8)
    box(5.2, 91.8, w_a, 10.8, [
        (0.0, f"{n_a_comp} completed four cycles"),
        (2.4, "of envafolimab"),
    ])

    arrow_down(x_b, 69.6, 91.8)
    arrow_right(x_b, 87.2, 80.4)
    box(87.2, 72.5, 43.6, 15.8, [
        (0.0, f"{n_b_early} ended neoadjuvant"),
        (2.4, "treatment early"),
        (2.4, "(2 after two cycles, 2 after"),
        (2.4, f"three cycles; {n_b_pers} personal)"),
    ])

    box(69.2, 91.8, w_b, 10.8, [
        (0.0, f"{n_b_comp} completed four cycles"),
        (2.4, "of envafolimab plus CAPEOX"),
    ])

    arrow_down(x_a, 102.6, 118.8)
    arrow_right(x_a, 23.2, 110.5)
    box(23.2, 104.7, 42.8, 11.6, [
        (0.0, f"{n_a_ww} did not have surgery"),
        (2.4, f"{n_a_ww} clinical complete response"),
        (4.2, "(watch-and-wait)"),
    ])

    box(5.2, 118.8, w_a, 10.8, [
        (0.0, f"{n_a_surg} underwent radical surgery"),
        (2.4, f"({n_a_surg} [100%] R0 resection)"),
    ])

    arrow_down(x_b, 102.6, 118.8)
    box(69.2, 118.8, w_b, 10.8, [
        (0.0, f"{n_b_surg} underwent radical surgery"),
        (2.4, f"({n_b_surg} [100%] R0 resection)"),
    ])
    x_b_dash = 123.5
    segment([(x_b_dash, 88.3), (x_b_dash, 124.2)], dashed=True)
    arrow_left(x_b_dash, 69.2 + w_b, 124.2, dashed=True)

    arrow_down(x_a, 129.6, 133.4)
    box(5.2, 133.4, w_a, 10.8, [
        (0.0, f"{n_a} included in modified"),
        (2.4, "intention-to-treat analysis"),
    ])
    x_a_dash = 55.4
    segment([(x_a_dash, 116.3), (x_a_dash, 138.8)], dashed=True)
    arrow_left(x_a_dash, 5.2 + w_a, 138.8, dashed=True)

    arrow_down(x_b, 129.6, 133.4)
    box(69.2, 133.4, w_b, 10.8, [
        (0.0, f"{n_b} included in modified"),
        (2.4, "intention-to-treat analysis"),
    ])

    save_figure(cvs.fig, out_dir, "Figure1_disposition")
    print(f"[fig1_consort] saved {out_dir / 'Figure1_disposition.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 1 CONSORT diagram.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    build_figure1(args.data_dir / "clinical/consort_counts.csv", args.out_dir)


if __name__ == "__main__":
    main()
