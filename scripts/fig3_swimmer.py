#!/usr/bin/env python3
"""Figure 3: Individual patient treatment timelines in Cohorts A and B."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from plot_utils import CLINICAL_PALETTE as PAL, FigureCanvas, apply_rcparams, open_spines, save_figure

ROOT = Path(__file__).resolve().parents[1]


def build_figure3(timelines_csv: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#1E2933", lw=0.55)
    df = pd.read_csv(timelines_csv, dtype={"trg": str})
    sub_a = df[df["cohort"] == "A"].sort_values("display_order").reset_index(drop=True)
    sub_b = df[df["cohort"] == "B"].sort_values("display_order").reset_index(drop=True)

    lane_mm = 3.78
    h_a = len(sub_a) * lane_mm
    h_b = len(sub_b) * lane_mm

    cvs = FigureCanvas(175.0, 183.5)
    cvs.text_mm(1.5, 6.8, "A", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(6.8, 6.8, "Cohort A: dMMR, envafolimab (n = 25)", fontsize=8.3, fontweight="bold", va="baseline", color=PAL["cohort_a_edge"])

    cvs.text_mm(89.5, 6.8, "B", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(94.8, 6.8, "Cohort B: pMMR, envafolimab + CAPEOX (n = 42)", fontsize=8.3, fontweight="bold", va="baseline", color=PAL["cohort_b_edge"])

    cvs.text_mm(5.2, 11.2, "ID", fontsize=6.6, fontweight="bold", color=PAL["mid"], ha="center")
    cvs.text_mm(12.2, 11.2, "TRG", fontsize=6.6, fontweight="bold", color=PAL["mid"], ha="center")
    cvs.text_mm(93.2, 11.2, "ID", fontsize=6.6, fontweight="bold", color=PAL["mid"], ha="center")
    cvs.text_mm(100.2, 11.2, "TRG", fontsize=6.6, fontweight="bold", color=PAL["mid"], ha="center")

    ax_a = cvs.add_axes_mm(16.8, 12.5, 67.2, h_a)
    ax_b = cvs.add_axes_mm(104.8, 12.5, 67.2, h_b)

    trg_colors = {
        "0": "#3F6E88",
        "1": "#4F8A7B",
        "2": "#A27B4C",
        "3": "#B55D56",
        "cCR": "#756299",
    }

    def draw_cohort_lanes(ax, sub_df: pd.DataFrame, active_col: str, active_edge: str, wash_col: str) -> None:
        open_spines(ax, lw=0.55)
        n_rows = len(sub_df)
        yform = ax.get_yaxis_transform()

        for idx, r in sub_df.iterrows():
            sid = str(r["study_id"]).strip()
            is_ccr = int(r["ccr"]) == 1
            raw_trg = "" if pd.isna(r["trg"]) else str(r["trg"]).strip()
            trg_str = "cCR" if is_ccr else (raw_trg if raw_trg else "—")

            ax.text(-0.172, idx, sid, transform=yform, ha="center", va="center",
                    fontsize=6.7, fontweight="medium", color=PAL["dark"], clip_on=False)
            ax.text(-0.068, idx, trg_str, transform=yform, ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color=trg_colors.get(trg_str, PAL["mid"]), clip_on=False)

            c1_wk = float(r["c1_day"]) / 7.0
            last_wk = float(r["last_dose_day"]) / 7.0
            ep_wk = float(r["endpoint_weeks"])

            ax.plot([c1_wk, ep_wk], [idx, idx], color=wash_col, lw=4.5, solid_capstyle="butt", zorder=2)
            ax.plot([c1_wk, last_wk], [idx, idx], color=active_col, lw=5.1, solid_capstyle="butt", zorder=3)

            cyc_wks = [
                float(r[col]) / 7.0
                for col in ("c1_day", "c2_day", "c3_day", "c4_day")
                if pd.notna(r[col])
            ]
            ax.scatter(cyc_wks, [idx] * len(cyc_wks), s=15.0, facecolor="#FFFFFF",
                       edgecolor=active_edge, linewidths=0.90, zorder=4)

            if is_ccr:
                ax.scatter([ep_wk], [idx], s=58, marker="*", facecolor=PAL["ccr"],
                           edgecolor="#1E2933", linewidths=0.55, zorder=6)
            elif int(r["pcr"]) == 1:
                ax.scatter([ep_wk], [idx], s=30, marker="D", facecolor="#4D7FA0",
                           edgecolor="#FFFFFF", linewidths=0.55, zorder=6)
            elif trg_str == "1":
                ax.scatter([ep_wk], [idx], s=30, marker="D", facecolor=PAL["trg1"],
                           edgecolor="#1E2933", linewidths=0.55, zorder=6)
            elif trg_str == "2":
                ax.scatter([ep_wk], [idx], s=29, marker="o", facecolor=PAL["trg2"],
                           edgecolor="#1E2933", linewidths=0.55, zorder=6)
            else:
                ax.scatter([ep_wk], [idx], s=29, marker="o", facecolor=PAL["trg3"],
                           edgecolor="#FFFFFF", linewidths=0.55, zorder=6)

        ax.set_xlim(-0.65, 25.0)
        ax.set_ylim(n_rows - 0.42, -0.58)
        ax.set_yticks([])
        ax.spines["left"].set_position(("data", -0.65))
        ax.spines["bottom"].set_bounds(-0.65, 25.0)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_xticklabels(["0", "5", "10", "15", "20", "25"], fontsize=7.3)
        ax.set_xlabel("Time from first dose (weeks)", fontsize=7.8, fontweight="medium", labelpad=3.0)
        ax.tick_params(axis="x", length=2.4, width=0.55, pad=2.2)

    draw_cohort_lanes(ax_a, sub_a, PAL["cohort_a_fill"], PAL["cohort_a_edge"], PAL["cohort_a_wash"])
    draw_cohort_lanes(ax_b, sub_b, PAL["cohort_b_fill"], PAL["cohort_b_edge"], PAL["cohort_b_wash"])

    ax_leg = cvs.add_axes_mm(2.0, 125.0, 83.0, 44.0)
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.axis("off")

    ax_leg.text(0.02, 0.90, "Treatment timeline", fontsize=7.4, fontweight="bold", color=PAL["dark"], va="center")
    left_items = [
        ("bar", PAL["cohort_a_fill"], "Active dosing (Cohort A)"),
        ("bar", PAL["cohort_b_fill"], "Active dosing (Cohort B)"),
        ("bar", "#CBD5E1", "Post-dosing interval"),
        ("cyc", PAL["dark"], "Administered cycle (C1–C4)"),
    ]
    for i_l, (kind, col, lbl) in enumerate(left_items):
        yy = 0.72 - i_l * 0.18
        if kind == "bar":
            ax_leg.plot([0.025, 0.110], [yy, yy], color=col, lw=4.8, solid_capstyle="butt")
        else:
            ax_leg.plot([0.025, 0.110], [yy, yy], color="#94A3B8", lw=2.8)
            ax_leg.scatter([0.044, 0.091], [yy, yy], s=15.0, facecolor="#FFFFFF", edgecolor=col, linewidths=0.90, zorder=5)
        ax_leg.text(0.138, yy, lbl, fontsize=7.0, color=PAL["dark"], va="center")

    ax_leg.text(0.555, 0.90, "Endpoint outcome", fontsize=7.4, fontweight="bold", color=PAL["dark"], va="center")
    right_items = [
        ("D", "#4D7FA0", "#FFFFFF", 30, "TRG 0 (pCR)"),
        ("D", PAL["trg1"], "#1E2933", 30, "TRG 1 (MPR)"),
        ("o", PAL["trg2"], "#1E2933", 29, "TRG 2"),
        ("o", PAL["trg3"], "#FFFFFF", 29, "TRG 3"),
        ("*", PAL["ccr"], "#1E2933", 56, "Nonoperative cCR (W&W)"),
    ]
    for i_r, (mk, fcol, ecol, sz, lbl) in enumerate(right_items):
        yy = 0.72 - i_r * 0.165
        ax_leg.scatter([0.585], [yy], s=sz, marker=mk, facecolor=fcol, edgecolor=ecol, linewidths=0.55, zorder=5)
        ax_leg.text(0.630, yy, lbl, fontsize=7.0, color=PAL["dark"], va="center")

    save_figure(cvs.fig, out_dir, "Figure3")
    print(f"[fig3_swimmer] saved {out_dir / 'Figure3.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 3 individual treatment timelines.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    build_figure3(args.data_dir / "clinical/treatment_timelines.csv", args.out_dir)


if __name__ == "__main__":
    main()
