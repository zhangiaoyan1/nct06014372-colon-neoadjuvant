#!/usr/bin/env python3
"""Figure 2: Clinical/pathological response rates, TRG distribution, and T/N stage transitions."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.patches as mpatches
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

from plot_utils import CLINICAL_PALETTE as PAL, FigureCanvas, apply_rcparams, open_spines, save_figure

ROOT = Path(__file__).resolve().parents[1]


def bezier_ribbon(ax, x0, y0_top, y0_bot, x1, y1_top, y1_bot, color, alpha=0.52, zorder=2) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top), (xm, y0_top), (xm, y1_top), (x1, y1_top),
        (x1, y1_bot), (xm, y1_bot), (xm, y0_bot), (x0, y0_bot), (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def draw_sankey(ax, links_df: pd.DataFrame, src_defs, tgt_defs, title: str, title_col: str, subtitle: str) -> None:
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(100.0, 0.0)
    ax.axis("off")

    ax.text(0.0, -3.5, title, fontsize=6.8, fontweight="bold", color=title_col, ha="left", va="bottom", clip_on=False)
    ax.text(100.0, -3.5, subtitle, fontsize=6.0, fontweight="medium", color=PAL["mid"], ha="right", va="bottom", clip_on=False)

    total_n = int(links_df["n"].sum())
    src_totals = links_df.groupby("source_stage")["n"].sum().to_dict()
    tgt_totals = links_df.groupby("target_stage")["n"].sum().to_dict()

    active_srcs = [(k, lbl, col) for k, lbl, col in src_defs if src_totals.get(k, 0) > 0]
    active_tgts = [(k, lbl, col) for k, lbl, col in tgt_defs if tgt_totals.get(k, 0) > 0]

    gap_src = 4.2 if len(active_srcs) <= 3 else 3.2
    gap_tgt = 3.0 if len(active_tgts) >= 5 else 4.2
    max_gap = max((len(active_srcs) - 1) * gap_src, (len(active_tgts) - 1) * gap_tgt)
    scale = (92.0 - max_gap) / float(total_n)

    def place_nodes(items, totals, gap):
        used = total_n * scale + (len(items) - 1) * gap
        y_cur = 4.0 + 0.5 * (92.0 - used)
        boxes = {}
        for k, lbl, col in items:
            cnt = totals[k]
            bh = max(cnt * scale, 1.8)
            boxes[k] = {
                "top": y_cur,
                "bot": y_cur + bh,
                "cnt": cnt,
                "lbl": lbl,
                "col": col,
                "cursor": y_cur,
                "unit": bh / cnt,
            }
            y_cur += bh + gap
        return boxes

    src_boxes = place_nodes(active_srcs, src_totals, gap_src)
    tgt_boxes = place_nodes(active_tgts, tgt_totals, gap_tgt)

    x_s0, x_s1 = 22.5, 27.5
    x_t0, x_t1 = 69.5, 74.5

    for info in src_boxes.values():
        ax.add_patch(mpatches.Rectangle(
            (x_s0, info["top"]), x_s1 - x_s0, info["bot"] - info["top"],
            facecolor=info["col"], edgecolor="#FFFFFF", linewidth=0.5, zorder=4,
        ))
        ym = 0.5 * (info["top"] + info["bot"])
        ax.text(x_s0 - 1.8, ym, f"{info['lbl']} ({info['cnt']})",
                ha="right", va="center", fontsize=6.2, fontweight="bold", color=PAL["dark"])

    tgt_labels = []
    for k, info in tgt_boxes.items():
        ax.add_patch(mpatches.Rectangle(
            (x_t0, info["top"]), x_t1 - x_t0, info["bot"] - info["top"],
            facecolor=info["col"], edgecolor="#FFFFFF", linewidth=0.5, zorder=4,
        ))
        tgt_labels.append([k, 0.5 * (info["top"] + info["bot"]), info])

    min_dy = 6.6
    for _ in range(4):
        for i in range(1, len(tgt_labels)):
            if tgt_labels[i][1] - tgt_labels[i - 1][1] < min_dy:
                mid = 0.5 * (tgt_labels[i][1] + tgt_labels[i - 1][1])
                tgt_labels[i - 1][1] = mid - 0.5 * min_dy
                tgt_labels[i][1] = mid + 0.5 * min_dy

    for k, y_lbl, info in tgt_labels:
        ym = 0.5 * (info["top"] + info["bot"])
        pct = 100.0 * info["cnt"] / total_n
        txt = f"{info['lbl']}: {info['cnt']} ({pct:.0f}%)" if pct >= 10.0 else f"{info['lbl']}: {info['cnt']}"
        fw = "bold" if k in ("ypT0", "ypN0", "cCR_non-surgical") else "medium"
        if abs(y_lbl - ym) > 1.2:
            ax.plot([x_t1 + 0.4, x_t1 + 1.8], [ym, y_lbl], color="#94A3B8", lw=0.5, zorder=3)
        ax.text(x_t1 + 2.1, y_lbl, txt, ha="left", va="center", fontsize=6.0, fontweight=fw, color=PAL["dark"])

    src_rank = {k: i for i, (k, _, _) in enumerate(active_srcs)}
    tgt_rank = {k: i for i, (k, _, _) in enumerate(active_tgts)}
    ordered = (
        links_df.assign(
            _sr=links_df["source_stage"].map(src_rank),
            _tr=links_df["target_stage"].map(tgt_rank),
        )
        .sort_values(["_sr", "_tr"])
    )

    for _, row in ordered.iterrows():
        sk, tk, n_v = row["source_stage"], row["target_stage"], int(row["n"])
        if n_v <= 0:
            continue
        sb, tb = src_boxes[sk], tgt_boxes[tk]
        sh, th = n_v * sb["unit"], n_v * tb["unit"]
        y0_t, y0_b = sb["cursor"], sb["cursor"] + sh
        y1_t, y1_b = tb["cursor"], tb["cursor"] + th
        sb["cursor"] += sh
        tb["cursor"] += th
        alpha = 0.56 if tk in ("ypT0", "ypN0", "cCR_non-surgical", "ypTis", "ypT1", "ypT2") else 0.35
        bezier_ribbon(ax, x_s1 + 0.2, y0_t, y0_b, x_t0 - 0.2, y1_t, y1_b, color=tb["col"], alpha=alpha, zorder=2)


def draw_panel_a(cvs: FigureCanvas, df_rates: pd.DataFrame) -> None:
    cvs.text_mm(1.8, 6.4, "A", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(7.2, 6.4, "Pathologic, composite, and interim C2 response", fontsize=8.2, fontweight="bold", va="baseline", color=PAL["dark"])

    ax_leg = cvs.add_axes_mm(13.0, 8.6, 80.5, 5.2)
    ax_leg.axis("off")
    ax_leg.legend(
        handles=[
            mpatches.Patch(facecolor=PAL["cohort_a_fill"], edgecolor="none", label="Cohort A: dMMR (n = 25)"),
            mpatches.Patch(facecolor=PAL["cohort_b_fill"], edgecolor="none", label="Cohort B: pMMR (n = 42)"),
        ],
        loc="center left",
        bbox_to_anchor=(0.01, 0.5),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        handlelength=0.95,
        handleheight=0.95,
        handletextpad=0.45,
        columnspacing=1.35,
    )

    ax = cvs.add_axes_mm(13.0, 14.8, 80.5, 46.8)
    open_spines(ax, lw=0.55)

    endpoints = [
        ("pCR", "pCR"),
        ("MPR", "MPR"),
        ("Composite CR", "Composite CR"),
        ("C2 PR", "Interim C2 PR"),
    ]
    centers = [10.8, 30.6, 50.4, 70.2]
    bar_w = 6.9
    offset = 3.80

    for idx_e, (ep_key, _) in enumerate(endpoints):
        xc = centers[idx_e]
        for coh, dx, fcol in [("A", -offset, PAL["cohort_a_fill"]), ("B", +offset, PAL["cohort_b_fill"])]:
            r = df_rates[(df_rates["cohort"] == coh) & (df_rates["endpoint"] == ep_key)].iloc[0]
            pct = 100.0 * float(r["rate"])
            k_num, n_den = int(r["numerator"]), int(r["denominator"])
            bx = xc + dx
            ax.bar(bx, pct, width=bar_w, color=fcol, edgecolor="none", zorder=3)
            ax.text(bx, pct + 5.8, f"{pct:.1f}%", ha="center", va="bottom",
                    fontsize=6.7, fontweight="bold", color=PAL["dark"], zorder=6, clip_on=False)
            ax.text(bx, pct + 1.3, f"({k_num}/{n_den})", ha="center", va="bottom",
                    fontsize=5.9, fontweight="medium", color=PAL["mid"], zorder=6, clip_on=False)

    ax.set_xlim(0.5, 80.5)
    ax.set_ylim(0.0, 104.0)
    ax.spines["left"].set_bounds(0.0, 100.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=7.0)
    ax.set_ylabel("Patients (%)", fontsize=7.6, fontweight="medium", labelpad=3.0)
    ax.set_xticks(centers)
    ax.set_xticklabels([lbl for _, lbl in endpoints], fontsize=7.1, fontweight="medium")
    ax.tick_params(axis="x", length=2.2, width=0.55, pad=2.8)
    ax.tick_params(axis="y", length=2.4, width=0.55, pad=2.2)


def draw_panel_b(cvs: FigureCanvas, df_trg: pd.DataFrame, df_c2: pd.DataFrame) -> None:
    cvs.text_mm(100.5, 6.4, "B", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(106.0, 6.4, "TRG and interim C2 radiological distribution", fontsize=8.2, fontweight="bold", va="baseline", color=PAL["dark"])

    cvs.text_mm(116.5, 11.4, "Pathologic TRG (% of mITT)", fontsize=6.5, fontweight="bold", color=PAL["mid"])
    ax_trg = cvs.add_axes_mm(116.5, 13.0, 59.5, 17.5)
    open_spines(ax_trg, lw=0.55)
    trg_cats = [
        ("TRG 0", "TRG 0 (pCR)", PAL["trg0"], "#FFFFFF"),
        ("TRG 1", "TRG 1", PAL["trg1"], "#1E2933"),
        ("TRG 2", "TRG 2", PAL["trg2"], "#1E2933"),
        ("TRG 3", "TRG 3", PAL["trg3"], "#FFFFFF"),
        ("W&W", "cCR (W&W)", PAL["ccr"], "#FFFFFF"),
    ]
    for idx_c, coh in enumerate(["A", "B"]):
        yc = 1.0 - idx_c
        sub = df_trg[df_trg["cohort"] == coh].set_index("category")
        left = 0.0
        for ck, _, col, tcol in trg_cats:
            nv, nt = int(sub.loc[ck, "n"]), int(sub.loc[ck, "total"])
            if nv == 0:
                continue
            pct = 100.0 * nv / nt
            ax_trg.barh(yc, pct, left=left, height=0.58, color=col, edgecolor="#FFFFFF", linewidth=0.55)
            if pct >= 12.0:
                ax_trg.text(left + 0.5 * pct, yc, f"{pct:.0f}% ({nv})", ha="center", va="center",
                            fontsize=5.5, fontweight="bold", color=tcol)
            elif pct >= 4.0:
                ax_trg.text(left + 0.5 * pct, yc, f"{nv}", ha="center", va="center",
                            fontsize=5.3, fontweight="bold", color=tcol)
            left += pct
    ax_trg.set_xlim(0, 100)
    ax_trg.set_ylim(-0.52, 1.52)
    ax_trg.set_yticks([1.0, 0.0])
    ax_trg.set_yticklabels(["Cohort A (25)", "Cohort B (42)"], fontsize=6.4, fontweight="bold")
    ax_trg.set_xticks([0, 25, 50, 75, 100])
    ax_trg.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=6.2)
    ax_trg.tick_params(axis="y", length=0, pad=2.2)

    ax_tleg = cvs.add_axes_mm(101.5, 34.0, 76.5, 5.2)
    ax_tleg.axis("off")
    ax_tleg.legend(
        handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=l) for _, l, c, _ in trg_cats],
        loc="center", ncol=5, frameon=False, fontsize=5.4, handlelength=0.9, handleheight=0.9,
        columnspacing=0.70, handletextpad=0.35,
    )

    cvs.text_mm(116.5, 42.0, "Interim C2 radiological response (% of mITT)", fontsize=6.5, fontweight="bold", color=PAL["mid"])
    ax_c2 = cvs.add_axes_mm(116.5, 43.6, 59.5, 17.5)
    open_spines(ax_c2, lw=0.55)
    c2_cats = [
        ("PR", "PR", PAL["c2_pr"], "#FFFFFF"),
        ("SD", "SD", PAL["c2_sd"], "#1E2933"),
        ("PD", "PD", PAL["c2_pd"], "#FFFFFF"),
    ]
    for idx_c, coh in enumerate(["A", "B"]):
        yc = 1.0 - idx_c
        sub = df_c2[df_c2["cohort"] == coh].set_index("category")
        left = 0.0
        for ck, _, col, tcol in c2_cats:
            nv, nt = int(sub.loc[ck, "n"]), int(sub.loc[ck, "total"])
            if nv == 0:
                continue
            pct = 100.0 * nv / nt
            ax_c2.barh(yc, pct, left=left, height=0.58, color=col, edgecolor="#FFFFFF", linewidth=0.55)
            lbl = f"{pct:.0f}% ({nv})" if pct >= 11.0 else f"{nv}"
            fs = 5.5 if pct >= 11.0 else 5.3
            ax_c2.text(left + 0.5 * pct, yc, lbl, ha="center", va="center", fontsize=fs, fontweight="bold", color=tcol)
            left += pct
    ax_c2.set_xlim(0, 100)
    ax_c2.set_ylim(-0.52, 1.52)
    ax_c2.set_yticks([1.0, 0.0])
    ax_c2.set_yticklabels(["Cohort A (25)", "Cohort B (42)"], fontsize=6.4, fontweight="bold")
    ax_c2.set_xticks([0, 25, 50, 75, 100])
    ax_c2.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=6.2)
    ax_c2.tick_params(axis="y", length=0, pad=2.2)

    ax_c2leg = cvs.add_axes_mm(116.5, 64.4, 59.5, 4.8)
    ax_c2leg.axis("off")
    ax_c2leg.legend(
        handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=f"C2 {l}") for _, l, c, _ in c2_cats],
        loc="center", ncol=3, frameon=False, fontsize=5.8, handlelength=0.9, handleheight=0.9,
        columnspacing=1.2, handletextpad=0.35,
    )


def draw_panel_c(cvs: FigureCanvas, df_ct: pd.DataFrame) -> None:
    cvs.text_mm(1.8, 76.0, "C", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(7.2, 76.0, "Primary tumor downstaging (cT → ypT)", fontsize=8.2, fontweight="bold", va="baseline", color=PAL["dark"])
    src_ct = [("cT2", "cT2", PAL["ct2"]), ("cT3", "cT3", PAL["ct3"]), ("cT4", "cT4", PAL["ct4"])]
    tgt_ct = [
        ("ypT0", "ypT0 (pCR)", PAL["trg0"]),
        ("ypTis", "ypTis", PAL["trg1"]),
        ("ypT1", "ypT1", PAL["trg1"]),
        ("ypT2", "ypT2", PAL["trg2"]),
        ("ypT3", "ypT3", PAL["trg3"]),
        ("ypT4", "ypT4", PAL["ypT4"]),
        ("cCR_non-surgical", "cCR (W&W)", PAL["ccr"]),
    ]
    draw_sankey(
        cvs.add_axes_mm(2.5, 82.8, 84.5, 34.5), df_ct[df_ct["cohort"] == "A"],
        src_ct, tgt_ct, "Cohort A: dMMR (n = 25)", PAL["cohort_a_edge"], "Pathologic T-downstaged: 16/24 (66.7%)",
    )
    draw_sankey(
        cvs.add_axes_mm(2.5, 123.5, 84.5, 35.5), df_ct[df_ct["cohort"] == "B"],
        src_ct, tgt_ct, "Cohort B: pMMR (n = 42)", PAL["cohort_b_edge"], "Pathologic T-downstaged: 28/42 (66.7%)",
    )


def draw_panel_d(cvs: FigureCanvas, df_cn: pd.DataFrame) -> None:
    cvs.text_mm(92.0, 76.0, "D", fontsize=11.0, fontweight="bold", va="baseline", color=PAL["dark"])
    cvs.text_mm(97.4, 76.0, "Nodal status conversion (cN → ypN)", fontsize=8.2, fontweight="bold", va="baseline", color=PAL["dark"])
    src_cn = [("cN0", "cN0", PAL["cn_neg"]), ("cN+", "cN+", PAL["cn_pos"]), ("cNx/unknown", "cNx", PAL["cn_unk"])]
    tgt_cn = [("ypN0", "ypN0", PAL["trg0"]), ("ypN+", "ypN+", PAL["trg3"]), ("cCR_non-surgical", "cCR (W&W)", PAL["ccr"])]
    draw_sankey(
        cvs.add_axes_mm(93.0, 82.8, 84.5, 34.5), df_cn[df_cn["cohort"] == "A"],
        src_cn, tgt_cn, "Cohort A: dMMR (n = 25)", PAL["cohort_a_edge"], "Pathologic cN+ → ypN0: 19/21 (90.5%)",
    )
    draw_sankey(
        cvs.add_axes_mm(93.0, 123.5, 84.5, 35.5), df_cn[df_cn["cohort"] == "B"],
        src_cn, tgt_cn, "Cohort B: pMMR (n = 42)", PAL["cohort_b_edge"], "Pathologic cN+ → ypN0: 23/35 (65.7%)",
    )


def build_figure2(data_dir: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#1E2933", lw=0.55)
    clin = data_dir / "clinical"
    df_rates = pd.read_csv(clin / "efficacy_rates.csv")
    df_trg = pd.read_csv(clin / "trg_distribution.csv")
    df_c2 = pd.read_csv(clin / "c2_response.csv")
    df_ct = pd.read_csv(clin / "ct_ypt_transitions.csv")
    df_cn = pd.read_csv(clin / "cn_ypn_transitions.csv")

    cvs = FigureCanvas(180.0, 162.5)
    draw_panel_a(cvs, df_rates)
    draw_panel_b(cvs, df_trg, df_c2)
    draw_panel_c(cvs, df_ct)
    draw_panel_d(cvs, df_cn)
    save_figure(cvs.fig, out_dir, "Figure2")
    print(f"[fig2_efficacy] saved {out_dir / 'Figure2.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 2 clinical and pathological outcomes.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    build_figure2(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
