#!/usr/bin/env python3
"""Figure 4: Post-treatment spatial transcriptomic landscape and external ICI cohorts."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import Normalize, TwoSlopeNorm

from external_ici_stats import FIG4G_10_MODULES, compute_external_auroc
from plot_utils import (
    CELLTYPE_13,
    CELLTYPE_COLOR,
    CMAP_AUC,
    CMAP_EXPR,
    CMAP_SPATIAL,
    CMAP_Z,
    DEFAULT_DPI,
    FigureCanvas,
    IMMUNE_LINEAGES_6,
    MAJOR_LINEAGES_7,
    MODULE_LABELS,
    PATIENT_META,
    apply_rcparams,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[1]
LABEL_PT = 11.5

DOMAINS = [
    ("IFN_APM", "IFN / APM", "#5B80A6"),
    ("TNK", "T / NK", "#4E8774"),
    ("HUMORAL", "Humoral", "#B5748B"),
    ("MYELOID", "Myeloid", "#7E9663"),
    ("LYMPHOID", "Lymphoid / Vasc.", "#83729C"),
    ("STROMA", "Stromal / ECM", "#C89F74"),
    ("WNT_EPI", "WNT / Epithelial", "#B86B66"),
]
DOMAIN_META = {k: (lbl, col) for k, lbl, col in DOMAINS}

PANEL_C_MODULES = [
    ("H1_IFNG_Response", "IFN_APM"),
    ("H1_TypeI_IFN_ISG", "IFN_APM"),
    ("H1_MHCI_Core", "IFN_APM"),
    ("H1_MHCI_APM_Proteasome", "IFN_APM"),
    ("H1_Immunoproteasome_Split", "IFN_APM"),
    ("H1_MHCII_APM", "IFN_APM"),
    ("Immune_Checkpoint_Signature", "IFN_APM"),
    ("H1_CXCL9_10_11", "IFN_APM"),
    ("T_Cytotoxicity_TNK", "TNK"),
    ("T_Abundance", "TNK"),
    ("T_Activation_Costim", "TNK"),
    ("T_Exhaustion_Dysfunction", "TNK"),
    ("H2_IGHG1", "HUMORAL"),
    ("H2_IGHA1_2", "HUMORAL"),
    ("H2_Activating_FcgR", "HUMORAL"),
    ("H2_Complement_C1Q", "HUMORAL"),
    ("Mye_Phagocytosis", "MYELOID"),
    ("Mye_ProInflam_Chemokine", "MYELOID"),
    ("Mye_SPP1_TREM2_Suppressive", "MYELOID"),
    ("Mye_Repair_Resolving", "MYELOID"),
    ("H3_Lymphoid_Organogenesis", "LYMPHOID"),
    ("H3_mRegDC_Mature", "LYMPHOID"),
    ("H3_HEV_Signature", "LYMPHOID"),
    ("H3_Pan_Endothelial", "LYMPHOID"),
    ("H5_Angiogenesis", "LYMPHOID"),
    ("H4_myCAF_FAP", "STROMA"),
    ("H4_ECM_Collagen", "STROMA"),
    ("H5_Wound_Healing_Repair", "STROMA"),
    ("H7_WNT_BetaCatenin", "WNT_EPI"),
    ("CRC_Epithelial_Identity", "WNT_EPI"),
]

STROMAL_LINEAGES = [
    ("Fibroblast", "Fibroblast", "#C89F74"),
    ("Smooth_Muscle_Mural", "Smooth muscle / mural", "#9E8B78"),
    ("Endothelial", "Endothelial", "#6A9A95"),
]

PANEL_D_PROGRAMS = [
    "H1_MHCI_Core",
    "H1_MHCI_APM_Proteasome",
    "H1_Immunoproteasome_Split",
    "H1_IFNG_Response",
    "H1_TypeI_IFN_ISG",
    "H1_MHCII_APM",
    "T_Cytotoxicity_TNK",
    "Immune_Checkpoint_Signature",
]

PANEL_E_GENE_GROUPS = [
    ("MHC-I core", ["HLA-A", "HLA-B", "HLA-C", "B2M", "NLRC5"], "#5B80A6"),
    ("APM & immunoproteasome", ["TAP1", "TAP2", "TAPBP", "PSMB8", "PSMB9", "PSMB10", "PSME1", "PSME2", "ERAP1"], "#528E91"),
    ("Immune checkpoint-related signature", ["CD274", "PDCD1", "PDCD1LG2", "IDO1", "LAG3"], "#83729C"),
    ("T/NK cytotoxicity", ["CD8A", "CD8B", "GZMA", "GZMB", "GZMK", "PRF1", "GNLY", "NKG7"], "#4E8774"),
]

BOUNDARY_LINEAGES = [
    ("Fibroblast", "Fibroblast", "#C89F74"),
    ("Smooth_Muscle_Mural", "Smooth muscle / mural", "#9E8B78"),
    ("Endothelial", "Endothelial", "#6A9A95"),
    ("Immune_Myeloid", "Immune myeloid", "#7E9663"),
]

BOUNDARY_PROGRAMS = [
    ("H1_MHCI_Core", "MHC-I core", "#3D687A"),
    ("H1_MHCI_APM_Proteasome", "MHC-I APM", "#6A9A95"),
    ("H1_Immunoproteasome_Split", "Immunoproteasome", "#B86B66"),
    ("H1_IFNG_Response", "IFN-γ response", "#7E9663"),
]

PANEL_G_ROWS = [
    ("Immune_Checkpoint_Signature", "Immune checkpoint-related signature", "IFN_APM"),
    ("H1_TypeI_IFN_ISG", "Type I IFN / ISG", "IFN_APM"),
    ("H1_CXCL9_10_11", "CXCL9/10/11–CXCR3", "IFN_APM"),
    ("H1_Immunoproteasome_Split", "Immunoproteasome", "IFN_APM"),
    ("H1_MHCI_APM_Proteasome", "MHC-I APM", "IFN_APM"),
    ("H1_MHCI_Core", "MHC-I core", "IFN_APM"),
    ("H1_IFNG_Response", "IFN-γ response", "IFN_APM"),
    ("T_Cytotoxicity_TNK", "T/NK cytotoxicity", "TNK"),
    ("H1_MHCII_APM", "MHC-II APM", "IFN_APM"),
    ("H3_Lymphoid_Organogenesis", "Lymphoid organogenesis / TLS", "LYMPHOID"),
]

PANEL_G_COLS = [
    ("pMMR_pooled", "pMMR pooled (n=57)", "pooled"),
    ("dMMR_pooled", "dMMR pooled (n=24)", "pooled"),
    ("GSE235919", "GSE235919 (n=34)", "pMMR"),
    ("GSE289583", "GSE289583 (n=8)", "pMMR"),
    ("GSE236581_pMMR", "GSE236581 pMMR (n=6)", "pMMR"),
    ("GSE179351", "GSE179351 (n=9)", "pMMR"),
    ("GSE236581_dMMR", "GSE236581 dMMR (n=14)", "dMMR"),
]

MAJOR_COLLAPSE = {
    "Malignant epithelial": "Malignant epithelial",
    "Nonmalignant epithelial": "Nonmalignant epithelial",
    "Epithelial uncertain": "Uncertain epithelial",
    "Fibroblast": "Stromal",
    "Smooth muscle / mural": "Stromal",
    "Endothelial": "Vascular",
    "Immune T": "Immune",
    "Immune NK": "Immune",
    "Immune B": "Immune",
    "Immune plasma": "Immune",
    "Immune myeloid": "Immune",
    "Immune mast": "Immune",
    "Unresolved / low confidence": "Unresolved / low confidence",
}


def bubble_area(det_pct: float) -> float:
    if det_pct <= 0.0:
        return 1.6
    return 4.2 + 40.8 * np.sqrt(min(float(det_pct), 20.0) / 20.0)


def configure_spatial_axes(ax, cx: float, cy: float, span_x: float = 9000.0, span_y: float = 7700.0) -> None:
    ax.set_xlim(cx - span_x / 2.0, cx + span_x / 2.0)
    ax.set_ylim(cy + span_y / 2.0, cy - span_y / 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.45)
        sp.set_edgecolor("#CBD5E1")
    ax.set_facecolor("#FAFAFA")


def draw_scalebar_1mm(ax, cx: float, cy: float, span_x: float = 9000.0, span_y: float = 7700.0,
                      show_label: bool = True, lw: float = 1.35, fontsize: float = 5.1) -> None:
    x0 = cx - span_x / 2.0 + 380.0
    x1 = x0 + 1000.0
    yb = cy + span_y / 2.0 - 350.0
    ax.plot([x0, x1], [yb, yb], color="#FFFFFF", lw=lw + 1.4, solid_capstyle="butt", zorder=19)
    ax.plot([x0, x1], [yb, yb], color="#1E293B", lw=lw, solid_capstyle="butt", zorder=20)
    if show_label:
        ax.text(
            0.5 * (x0 + x1), yb - 220.0, "1 mm",
            ha="center", va="bottom", fontsize=fontsize, color="#1E293B", fontweight="medium",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
            zorder=20,
        )


def load_spatial_inputs(data_dir: Path, tables_dir: Path) -> dict:
    sp_dir = data_dir / "spatial"
    cells = pd.read_csv(sp_dir / "single_cell_annotations.csv.gz")
    cells["major_group"] = cells["celltype"].map(MAJOR_COLLAPSE)
    bins50 = pd.read_csv(sp_dir / "bins_50um_module_scores.tsv.gz", sep="\t")

    auc_path = tables_dir / "fig4g_10programs_auroc.tsv"
    p_path = tables_dir / "fig4g_10programs_nominal_p.tsv"
    if auc_path.is_file() and p_path.is_file():
        g_auc = pd.read_csv(auc_path, sep="\t").set_index("module_id")
        g_p = pd.read_csv(p_path, sep="\t").set_index("module_id")
    else:
        _, auc_w, p_w, _ = compute_external_auroc(data_dir)
        g_auc = auc_w.set_index("module_id").loc[FIG4G_10_MODULES]
        g_p = p_w.set_index("module_id").loc[FIG4G_10_MODULES]

    centers = {}
    for pt in ("Pt1", "Pt2", "Pt3", "Pt4"):
        sc_p = cells[cells["patient"] == pt]
        b5_p = bins50[bins50["patient"] == pt]
        xmin = min(float(sc_p["x_um"].min()), float(b5_p["x"].min()))
        xmax = max(float(sc_p["x_um"].max()), float(b5_p["x"].max()))
        ymin = min(float(sc_p["y_um"].min()), float(b5_p["y"].min()))
        ymax = max(float(sc_p["y_um"].max()), float(b5_p["y"].max()))
        centers[pt] = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))

    return {
        "cells": cells,
        "bins50": bins50,
        "c_mod": pd.read_csv(sp_dir / "compartment_50um_zscores.tsv", sep="\t").set_index("module_id"),
        "d_lin": pd.read_csv(sp_dir / "stromal_lineage_zscores.tsv", sep="\t"),
        "e_key27": pd.read_csv(sp_dir / "stromal_key27_expression.tsv", sep="\t"),
        "f_boundary": pd.read_csv(sp_dir / "pt4_boundary_scores.tsv", sep="\t"),
        "g_auc": g_auc,
        "g_p": g_p,
        "centers": centers,
        "span_x": 9000.0,
        "span_y": 7700.0,
    }


def draw_panel_a(cvs: FigureCanvas, d: dict) -> None:
    cvs.text_mm(1.6, 5.2, "a", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")
    cells = d["cells"]
    sx, sy = d["span_x"], d["span_y"]
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]

    box_w, box_h = 40.5, 34.65
    x_starts = [6.2, 49.0, 91.8, 134.6]
    layers = [
        ("Unresolved / low confidence", 0.075, 0.70, 2),
        ("Epithelial uncertain", 0.115, 0.84, 3),
        ("Smooth muscle / mural", 0.120, 0.85, 4),
        ("Fibroblast", 0.120, 0.85, 4),
        ("Nonmalignant epithelial", 0.125, 0.87, 5),
        ("Malignant epithelial", 0.125, 0.87, 5),
        ("Endothelial", 0.180, 0.90, 6),
        ("Immune plasma", 0.230, 0.93, 7),
        ("Immune myeloid", 0.230, 0.93, 7),
        ("Immune T", 0.250, 0.94, 8),
        ("Immune B", 0.250, 0.94, 8),
        ("Immune NK", 0.400, 0.96, 9),
        ("Immune mast", 0.440, 0.96, 9),
    ]

    for idx, pt in enumerate(pts):
        sub = cells[cells["patient"] == pt]
        ax = cvs.add_axes_mm(x_starts[idx], 7.8, box_w, box_h)
        cx, cy = d["centers"][pt]
        configure_spatial_axes(ax, cx, cy, sx, sy)

        for cat, pt_sz, alpha_v, z_v in layers:
            g = sub[sub["celltype"] == cat]
            if len(g) == 0:
                continue
            ax.scatter(
                g["x_um"], g["y_um"], s=pt_sz, c=CELLTYPE_COLOR[cat],
                marker="o", linewidths=0, alpha=alpha_v, rasterized=True, zorder=z_v,
            )

        draw_scalebar_1mm(ax, cx, cy, sx, sy, show_label=(idx == 0), lw=1.4, fontsize=5.2)
        meta = PATIENT_META[pt]
        ax.text(0.0, 1.038, meta["full"], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.0, fontweight="bold", color=meta["color"])
        ax.text(1.0, 1.038, f"n = {len(sub):,}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.2, color="#64748B")

    ax_leg = cvs.add_axes_mm(3.5, 43.3, 173.5, 6.8)
    ax_leg.axis("off")
    ax_leg.legend(
        handles=[mpatches.Patch(facecolor=col, edgecolor="none", label=lbl) for lbl, col in CELLTYPE_13],
        loc="center", ncol=7, frameon=False, fontsize=5.0, handlelength=0.92, handleheight=0.76,
        columnspacing=0.92, labelspacing=0.35, handletextpad=0.38,
    )


def draw_panel_b(cvs: FigureCanvas, d: dict) -> None:
    cvs.text_mm(1.6, 55.8, "b", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")
    cells = d["cells"]
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]
    y_pos = np.arange(len(pts))[::-1]

    tot_n = len(cells)
    cvs.text_mm(6.2, 58.2, f"All segmented cells (N = {tot_n:,})", fontsize=5.3, fontweight="bold", color="#334155")
    ax1 = cvs.add_axes_mm(15.0, 60.0, 27.2, 16.0)

    denom_all = cells.groupby("patient").size().to_dict()
    maj_counts = cells.groupby(["patient", "major_group"]).size().unstack(fill_value=0)
    lefts = np.zeros(len(pts))
    for lin_key, _, col in MAJOR_LINEAGES_7:
        vals = np.array([
            100.0 * float(maj_counts.loc[pt, lin_key]) / denom_all[pt] if lin_key in maj_counts.columns else 0.0
            for pt in pts
        ])
        ax1.barh(y_pos, vals, left=lefts, height=0.66, color=col, edgecolor="#FFFFFF", linewidth=0.35)
        lefts += vals

    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 3.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([PATIENT_META[p]["full"] for p in pts], fontsize=5.25)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=4.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=2.0)
    ax1.tick_params(axis="x", pad=1.4)

    for idx, pt in enumerate(pts):
        ax1.text(102.5, y_pos[idx], f"N={denom_all[pt]:,}", va="center", ha="left",
                 fontsize=4.7, color="#475569", clip_on=False)

    ax1_leg1 = cvs.add_axes_mm(2.0, 78.8, 53.0, 5.2)
    ax1_leg1.axis("off")
    ax1_leg1.legend(
        handles=[mpatches.Patch(facecolor=c, label=lbl) for _, lbl, c in MAJOR_LINEAGES_7[:6]],
        loc="upper left", ncol=3, frameon=False, fontsize=4.7, handlelength=0.85, handleheight=0.70,
        columnspacing=0.62, labelspacing=0.25, borderaxespad=0.0,
    )

    ax1_leg2 = cvs.add_axes_mm(2.0, 83.9, 53.0, 3.0)
    ax1_leg2.axis("off")
    _, unres_lbl, unres_col = MAJOR_LINEAGES_7[6]
    ax1_leg2.legend(
        handles=[mpatches.Patch(facecolor=unres_col, label=unres_lbl)],
        loc="upper left", ncol=1, frameon=False, fontsize=4.7, handlelength=0.85, handleheight=0.70, borderaxespad=0.0,
    )

    imm = cells[cells["is_immune"] == 1]
    tot_imm = len(imm)
    cvs.text_mm(6.2, 89.8, f"Annotated immune cells (n = {tot_imm:,})", fontsize=5.3, fontweight="bold", color="#334155")
    ax2 = cvs.add_axes_mm(15.0, 91.6, 27.2, 16.0)

    denom_imm = imm.groupby("patient").size().to_dict()
    imm_counts = imm.groupby(["patient", "celltype"]).size().unstack(fill_value=0)
    lefts = np.zeros(len(pts))
    for lin_key, col in IMMUNE_LINEAGES_6:
        vals = np.array([
            100.0 * float(imm_counts.loc[pt, lin_key]) / denom_imm[pt] if lin_key in imm_counts.columns else 0.0
            for pt in pts
        ])
        ax2.barh(y_pos, vals, left=lefts, height=0.66, color=col, edgecolor="#FFFFFF", linewidth=0.35)
        lefts += vals

    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.55, 3.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([PATIENT_META[p]["full"] for p in pts], fontsize=5.25)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=4.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", length=0, pad=2.0)
    ax2.tick_params(axis="x", pad=1.4)

    for idx, pt in enumerate(pts):
        imm_pct = 100.0 * denom_imm[pt] / denom_all[pt]
        ax2.text(102.2, y_pos[idx], f"n={denom_imm[pt]:,} ({imm_pct:.1f}%)", va="center", ha="left",
                 fontsize=4.6, color="#475569", clip_on=False)

    ax2_leg = cvs.add_axes_mm(2.0, 111.0, 53.0, 7.0)
    ax2_leg.axis("off")
    handles_imm = [
        mpatches.Patch(facecolor=c, label=lbl.replace("Immune ", "").capitalize() if lbl != "Immune NK" else "NK cell")
        for lbl, c in IMMUNE_LINEAGES_6
    ]
    ax2_leg.legend(
        handles=handles_imm, loc="upper left", ncol=3, frameon=False, fontsize=4.85,
        handlelength=0.88, handleheight=0.74, columnspacing=0.98, labelspacing=0.26, borderaxespad=0.0,
    )


def draw_panel_c(cvs: FigureCanvas, d: dict) -> None:
    cvs.text_mm(56.6, 55.8, "c", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")
    c_df = d["c_mod"]
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]
    mod_keys = [m for m, _ in PANEL_C_MODULES]
    dom_keys = [dom for _, dom in PANEL_C_MODULES]
    mat = c_df.loc[mod_keys, pts].values.astype(float)

    ax = cvs.add_axes_mm(94.8, 60.0, 16.4, 54.4)
    norm = TwoSlopeNorm(vmin=-1.6, vcenter=0.0, vmax=1.6)
    im = ax.imshow(mat, aspect="auto", cmap=CMAP_Z, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(len(pts)))
    ax.set_xticklabels(pts, fontsize=5.2, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=3.8)

    ax.set_yticks(np.arange(len(mod_keys)))
    ax.set_yticklabels([MODULE_LABELS[m] for m in mod_keys], fontsize=4.85)
    ax.tick_params(axis="y", length=0, pad=3.8)

    for tick_lbl, m in zip(ax.get_yticklabels(), mod_keys):
        if m == "Immune_Checkpoint_Signature":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#111827")

    for r in range(len(mod_keys) - 1):
        if dom_keys[r] != dom_keys[r + 1]:
            ax.axhline(r + 0.5, color="#334155", lw=0.65)
        else:
            ax.axhline(r + 0.5, color="#FFFFFF", lw=0.35)
    for c_i in range(len(pts) - 1):
        ax.axvline(c_i + 0.5, color="#FFFFFF", lw=0.45)

    ax.set_xlim(-0.5, len(pts) - 0.5)
    ax.set_ylim(len(mod_keys) - 0.5, -0.5)

    xform = ax.get_xaxis_transform()
    for c_i, pt in enumerate(pts):
        ax.plot([c_i - 0.36, c_i + 0.36], [1.022, 1.022], color=PATIENT_META[pt]["color"],
                lw=2.1, solid_capstyle="butt", transform=xform, clip_on=False)

    ax_strip = cvs.add_axes_mm(93.6, 60.0, 0.85, 54.4)
    ax_strip.set_xlim(0, 1)
    ax_strip.set_ylim(len(mod_keys) - 0.5, -0.5)
    ax_strip.axis("off")
    for r, dk in enumerate(dom_keys):
        ax_strip.add_patch(mpatches.Rectangle((0, r - 0.5), 1, 1, facecolor=DOMAIN_META[dk][1], edgecolor="none"))

    ax_dleg = cvs.add_axes_mm(56.4, 115.2, 36.2, 6.8)
    ax_dleg.axis("off")
    ax_dleg.legend(
        handles=[mpatches.Patch(facecolor=col, label=lbl) for _, lbl, col in DOMAINS],
        loc="upper left", ncol=2, frameon=False, fontsize=4.45, handlelength=0.8, handleheight=0.68,
        columnspacing=0.60, labelspacing=0.2, borderaxespad=0.0,
    )

    cax = cvs.add_axes_mm(94.0, 116.1, 17.2, 1.75)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1.5, 0.0, 1.5])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=4.7, length=1.4, pad=0.9)
    cax.set_xlabel("50-μm stromal–vascular Z-score", fontsize=4.75, labelpad=1.1)


def draw_panel_d(cvs: FigureCanvas, d: dict) -> None:
    cvs.text_mm(113.4, 55.8, "d", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")
    df_d = d["d_lin"]
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]

    rows_mat, row_labels, row_cols, row_concordant = [], [], [], []
    for lin_key, _, lin_col in STROMAL_LINEAGES:
        sub_l = df_d[df_d["celltype"] == lin_key].set_index("module_id")
        for mk in PANEL_D_PROGRAMS:
            r = sub_l.loc[mk]
            rows_mat.append([
                float(r["Pt1_z_all"]), float(r["Pt2_z_all"]), float(r["Pt3_z_all"]), float(r["Pt4_z_all"]),
                float(r["Pt1_z_high_interm"]), float(r["Pt2_z_high_interm"]),
                float(r["Pt3_z_high_interm"]), float(r["Pt4_z_high_interm"]),
            ])
            row_labels.append(MODULE_LABELS[mk])
            row_cols.append(lin_col)
            row_concordant.append(int(r["concordant_rank"]) == 1)

    mat = np.array(rows_mat, dtype=float)
    n_rows, n_cols = mat.shape

    ax = cvs.add_axes_mm(149.8, 60.0, 27.6, 54.4)
    norm = TwoSlopeNorm(vmin=-1.45, vcenter=0.0, vmax=1.45)
    im = ax.imshow(mat, aspect="auto", cmap=CMAP_Z, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(pts + pts, fontsize=4.55, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=2.2)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=4.65)
    ax.tick_params(axis="y", length=0, pad=3.6)

    for idx_r, tick_lbl in enumerate(ax.get_yticklabels()):
        if row_labels[idx_r] == "Immune checkpoint-related signature":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#111827")

    for r in range(n_rows - 1):
        ax.axhline(r + 0.5, color="#1E293B" if (r + 1) % 8 == 0 else "#FFFFFF", lw=0.95 if (r + 1) % 8 == 0 else 0.35)
    for c_i in range(n_cols - 1):
        ax.axvline(c_i + 0.5, color="#1E293B" if c_i == 3 else "#FFFFFF", lw=1.05 if c_i == 3 else 0.40)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)

    xform = ax.get_xaxis_transform()
    for c_i in range(n_cols):
        pt = pts[c_i % 4]
        ax.plot([c_i - 0.36, c_i + 0.36], [1.014, 1.014], color=PATIENT_META[pt]["color"],
                lw=1.8, solid_capstyle="butt", transform=xform, clip_on=False)

    for x0, x1, g_lbl, g_col in [
        (-0.42, 3.42, "All annotated\ncells", "#334155"),
        (3.58, 7.42, "High- & interm.-\nconfidence cells", "#487A6C"),
    ]:
        ax.plot([x0, x1], [1.066, 1.066], color=g_col, lw=1.2, transform=xform, clip_on=False)
        ax.text(0.5 * (x0 + x1), 1.076, g_lbl, ha="center", va="bottom",
                fontsize=4.25, linespacing=0.95, fontweight="bold", color=g_col, transform=xform, clip_on=False)

    yform = ax.get_yaxis_transform()
    for r_i, ok in enumerate(row_concordant):
        if ok:
            ax.scatter([1.028], [r_i], s=4.5, color="#487A6C", transform=yform, clip_on=False, zorder=6)

    ax_strip = cvs.add_axes_mm(148.5, 60.0, 0.9, 54.4)
    ax_strip.set_xlim(0, 1)
    ax_strip.set_ylim(n_rows - 0.5, -0.5)
    ax_strip.axis("off")
    for r_i, lcol in enumerate(row_cols):
        ax_strip.add_patch(mpatches.Rectangle((0, r_i - 0.5), 1, 1, facecolor=lcol, edgecolor="none"))
    for sep_r in (7.5, 15.5):
        ax_strip.plot([0, 1], [sep_r, sep_r], color="#FFFFFF", lw=0.8)

    ax_lleg = cvs.add_axes_mm(114.0, 115.1, 35.2, 6.8)
    ax_lleg.axis("off")
    handles = [mpatches.Patch(facecolor=col, label=lbl) for _, lbl, col in STROMAL_LINEAGES] + [
        mlines.Line2D([], [], color="#487A6C", marker="o", linestyle="None", markersize=2.6, label="Concordant rank")
    ]
    ax_lleg.legend(
        handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=4.45,
        handlelength=0.8, handleheight=0.68, columnspacing=0.60, labelspacing=0.22, borderaxespad=0.0,
    )

    cax = cvs.add_axes_mm(149.8, 116.1, 27.6, 1.75)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1.2, 0.0, 1.2])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=4.7, length=1.4, pad=0.9)
    cax.set_xlabel("Within-lineage gene Z-score", fontsize=4.75, labelpad=1.1)


def draw_panel_e(cvs: FigureCanvas, d: dict) -> None:
    cvs.text_mm(1.6, 128.4, "e", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")
    df_k = d["e_key27"]
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]

    genes = [g for _, gl, _ in PANEL_E_GENE_GROUPS for g in gl]
    row_defs = [(lk, ll, lc, pt) for lk, ll, lc in STROMAL_LINEAGES for pt in pts]
    n_rows, n_cols = len(row_defs), len(genes)
    lookup = df_k.set_index(["celltype", "patient", "gene"])

    ax = cvs.add_axes_mm(34.0, 131.8, 117.2, 34.8)
    ax.set_facecolor("#FCFBF9")
    norm_expr = Normalize(vmin=0.0, vmax=10.5)

    for r in range(n_rows):
        ax.axhline(r, color="#F1EFEA", lw=0.45, zorder=1)
    for c in range(n_cols):
        ax.axvline(c, color="#F1EFEA", lw=0.45, zorder=1)
    for sep_r in (3.5, 7.5):
        ax.axhline(sep_r, color="#475569", lw=0.75, zorder=3)

    for r_i, (lin_key, _, _, pt) in enumerate(row_defs):
        for c_i, gene in enumerate(genes):
            rec = lookup.loc[(lin_key, pt, gene)]
            expr_v = float(rec["pseudobulk_log2cpm"])
            det_v = float(rec["detection_rate_pct"])
            s_area = bubble_area(det_v)
            if det_v <= 0.0:
                ax.scatter([c_i], [r_i], s=s_area, facecolor="#E2E8F0", edgecolors="none", alpha=0.65, zorder=3)
            else:
                ax.scatter([c_i], [r_i], s=s_area, c=[expr_v], cmap=CMAP_EXPR, norm=norm_expr,
                           edgecolors="#334155", linewidths=0.35, zorder=5)

    ax.set_xlim(-0.55, n_cols - 0.45)
    ax.set_ylim(n_rows - 0.45, -0.55)

    xform = ax.get_xaxis_transform()
    col_cursor = 0
    for grp_name, gl, grp_col in PANEL_E_GENE_GROUPS:
        start = col_cursor - 0.38
        end = col_cursor + len(gl) - 0.62
        if col_cursor > 0:
            ax.axvline(col_cursor - 0.5, color="#334155", lw=0.80, zorder=4)
        ax.plot([start, end], [1.035, 1.035], color=grp_col, lw=1.55, transform=xform, clip_on=False, solid_capstyle="butt")
        x_txt = 0.5 * (start + end) - (0.30 if grp_name == "APM & immunoproteasome" else 0.0)
        ax.text(x_txt, 1.058, grp_name, ha="center", va="bottom", fontsize=4.85,
                fontweight="bold", color=grp_col, transform=xform, clip_on=False)
        col_cursor += len(gl)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([PATIENT_META[pt]["full"] for _, _, _, pt in row_defs], fontsize=4.95)
    ax.tick_params(axis="y", length=0, pad=2.6)
    for tick_lbl, (_, _, _, pt) in zip(ax.get_yticklabels(), row_defs):
        tick_lbl.set_color(PATIENT_META[pt]["color"])
        tick_lbl.set_fontweight("medium")

    ax_lstrip = cvs.add_axes_mm(16.0, 131.8, 1.0, 34.8)
    ax_lstrip.set_xlim(0, 1)
    ax_lstrip.set_ylim(n_rows - 0.45, -0.55)
    ax_lstrip.axis("off")
    for r0, r1, llbl, lcol in [
        (0, 3, "Fibroblast", "#C89F74"),
        (4, 7, "Smooth muscle\n/ mural", "#9E8B78"),
        (8, 11, "Endothelial", "#6A9A95"),
    ]:
        ax_lstrip.add_patch(mpatches.Rectangle((0.15, r0 - 0.38), 0.85, (r1 - r0) + 0.76, facecolor=lcol, edgecolor="none"))
        ax_lstrip.text(-0.55, 0.5 * (r0 + r1), llbl, ha="right", va="center", fontsize=5.0, fontweight="bold", color="#1E293B", clip_on=False)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(genes, fontsize=5.15, fontstyle="italic", rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=1.6, pad=1.3)

    cax = cvs.add_axes_mm(154.2, 134.8, 22.8, 2.0)
    sm = plt.cm.ScalarMappable(cmap=CMAP_EXPR, norm=norm_expr)
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 3, 6, 9])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=4.8, length=1.4, pad=1.0)
    cax.xaxis.set_label_position("top")
    cax.set_xlabel("Expression log₂(CPM + 1)", fontsize=4.95, fontweight="medium", labelpad=1.6)

    ax_dotleg = cvs.add_axes_mm(152.6, 145.0, 26.2, 19.5)
    ax_dotleg.set_xlim(0, 1)
    ax_dotleg.set_ylim(0, 1)
    ax_dotleg.axis("off")
    ax_dotleg.text(0.50, 0.90, "Detection rate (% stromal–vasc. cells)", fontsize=4.8, fontweight="medium", va="center", ha="center", color="#334155")

    for idx_v, (v_det, v_lbl) in enumerate([(0.5, "0.5%"), (2.0, "2%"), (8.0, "8%"), (20.0, "≥20%")]):
        xp = 0.11 + idx_v * 0.255
        ax_dotleg.scatter([xp], [0.56], s=bubble_area(v_det), facecolor="#D7BA9E", edgecolors="#334155", linewidths=0.4, clip_on=False)
        ax_dotleg.text(xp, 0.27, v_lbl, fontsize=4.65, va="center", ha="center", color="#1E293B")

    ax_dotleg.scatter([0.20], [0.06], s=1.8, facecolor="#CBD5E1", edgecolors="none", clip_on=False)
    ax_dotleg.text(0.26, 0.06, "0% (not detected)", fontsize=4.45, va="center", ha="left", color="#64748B")


def draw_panel_f(cvs: FigureCanvas, d: dict) -> None:
    y_off = 14.0
    cvs.text_mm(1.6, 166.8 + y_off, "f", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")

    cells = d["cells"]
    bins50 = d["bins50"]
    boundary_df = d["f_boundary"]
    sx, sy = d["span_x"], d["span_y"]

    bg_tint = {
        "Malignant epithelial": "#EFE0DE",
        "Nonmalignant epithelial": "#DFE7EE",
        "Epithelial uncertain": "#E8EEF2",
        "Fibroblast": "#F2EAE0",
        "Smooth muscle / mural": "#EDE7DF",
        "Endothelial": "#E1ECEB",
        "Unresolved / low confidence": "#ECEEF1",
    }

    sp_w, sp_h = 21.8, 18.65
    x_sp = [5.2, 28.6]
    pts_f = ["Pt3", "Pt4"]

    for idx, pt in enumerate(pts_f):
        ax = cvs.add_axes_mm(x_sp[idx], 171.2 + y_off, sp_w, sp_h)
        sub = cells[cells["patient"] == pt]
        cx, cy = d["centers"][pt]
        configure_spatial_axes(ax, cx, cy, sx, sy)

        non_imm = sub[sub["is_immune"] == 0]
        bg_cols = non_imm["celltype"].map(bg_tint).fillna("#ECEEF1").values
        ax.scatter(non_imm["x_um"], non_imm["y_um"], s=0.065, c=bg_cols, marker="o",
                   linewidths=0, alpha=0.80, rasterized=True, zorder=2)

        sub_im = sub[sub["is_immune"] == 1]
        for ikey, icol in IMMUNE_LINEAGES_6:
            gi = sub_im[sub_im["celltype"] == ikey]
            if len(gi) == 0:
                continue
            s_imm = 0.38 if ikey in ("Immune NK", "Immune mast") else 0.26
            ax.scatter(gi["x_um"], gi["y_um"], s=s_imm, c=icol, marker="o",
                       linewidths=0, alpha=0.92, rasterized=True, zorder=6)

        draw_scalebar_1mm(ax, cx, cy, sx, sy, show_label=(idx == 0), lw=1.15, fontsize=4.6)
        meta = PATIENT_META[pt]
        ax.text(0.5, 1.045, f"{pt} ({meta['resp']}, nᵢ={len(sub_im):,})",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=4.75, fontweight="bold", color=meta["color"])

    cvs.text_mm(1.6, 180.5 + y_off, "Immune\ncells", fontsize=4.65, fontweight="bold", color="#334155", va="center", ha="left", rotation=90)

    ax_imleg = cvs.add_axes_mm(4.5, 190.5 + y_off, 46.8, 5.8)
    ax_imleg.axis("off")
    im_handles = [
        mpatches.Patch(facecolor="#EFE0DE", label="Malignant bg"),
        mpatches.Patch(facecolor="#DFE7EE", label="Stromal/epi bg"),
    ] + [
        mlines.Line2D([], [], color=c, marker="o", linestyle="None", markersize=3.2,
                      label=lbl.replace("Immune ", "").capitalize() if lbl != "Immune NK" else "NK")
        for lbl, c in IMMUNE_LINEAGES_6
    ]
    ax_imleg.legend(handles=im_handles, loc="center", ncol=4, frameon=False, fontsize=4.35,
                    handlelength=0.75, handletextpad=0.25, columnspacing=0.55, labelspacing=0.22)

    norm_sp = Normalize(vmin=-0.6, vmax=1.8)
    for idx, pt in enumerate(pts_f):
        ax = cvs.add_axes_mm(x_sp[idx], 199.8 + y_off, sp_w, sp_h)
        sub_50 = bins50[bins50["patient"] == pt]
        cx, cy = d["centers"][pt]
        configure_spatial_axes(ax, cx, cy, sx, sy)

        vals = np.clip(sub_50["mhci_core_z"].values.astype(float), -0.6, 1.8)
        order = np.argsort(vals)
        ax.scatter(
            sub_50["x"].values[order], sub_50["y"].values[order],
            s=0.52, c=vals[order], cmap=CMAP_SPATIAL, norm=norm_sp,
            marker="s", linewidths=0, rasterized=True, zorder=4,
        )
        draw_scalebar_1mm(ax, cx, cy, sx, sy, show_label=(idx == 0), lw=1.15, fontsize=4.6)
        ax.text(0.5, 1.038, f"{pt}: 50-μm MHC-I core", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#334155")

    cvs.text_mm(1.6, 209.1 + y_off, "MHC-I\n50 μm", fontsize=4.65, fontweight="bold", color="#334155", va="center", ha="left", rotation=90)

    cax_sp = cvs.add_axes_mm(8.0, 220.4 + y_off, 39.5, 1.65)
    sm_sp = plt.cm.ScalarMappable(cmap=CMAP_SPATIAL, norm=norm_sp)
    cb_sp = plt.colorbar(sm_sp, cax=cax_sp, orientation="horizontal", ticks=[-0.5, 0.0, 0.5, 1.0, 1.5])
    cb_sp.outline.set_linewidth(0.4)
    cax_sp.tick_params(labelsize=4.55, length=1.3, pad=0.8)
    cax_sp.set_xlabel("In situ 50-μm MHC-I core Z-score", fontsize=4.6, labelpad=0.9)

    cvs.text_mm(76.8, 169.0 + y_off, "Pt4 boundary: Exterior (<0 μm) vs. Interior (>0 μm)",
                ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#1E293B")

    grid_x = [58.0, 81.2]
    grid_y = [173.6 + y_off, 204.2 + y_off]
    gw, gh = 18.8, 22.0

    for idx_l, (lin_key, lin_lbl, lin_col) in enumerate(BOUNDARY_LINEAGES):
        ax = cvs.add_axes_mm(grid_x[idx_l % 2], grid_y[idx_l // 2], gw, gh)
        sub_l = boundary_df[boundary_df["celltype"] == lin_key]
        hi_first = sub_l[sub_l["confidence_subset"] == "high_interm"].iloc[0]
        n_ext, n_int = int(hi_first["ext_n_cells"]), int(hi_first["int_n_cells"])

        for mk, _, pcol in BOUNDARY_PROGRAMS:
            r_all = sub_l[(sub_l["confidence_subset"] == "all") & (sub_l["module_id"] == mk)].iloc[0]
            r_hi = sub_l[(sub_l["confidence_subset"] == "high_interm") & (sub_l["module_id"] == mk)].iloc[0]

            ax.plot([0, 1], [float(r_all["exterior_log2cpm"]), float(r_all["interior_log2cpm"])],
                    color=pcol, lw=0.85, linestyle="--", alpha=0.55, zorder=2)
            ax.scatter([0, 1], [float(r_all["exterior_log2cpm"]), float(r_all["interior_log2cpm"])],
                       s=9, facecolor="#FFFFFF", edgecolor=pcol, linewidths=0.65, alpha=0.75, zorder=3)

            ax.plot([0, 1], [float(r_hi["exterior_log2cpm"]), float(r_hi["interior_log2cpm"])],
                    color=pcol, lw=1.45, linestyle="-", zorder=4)
            ax.scatter([0, 1], [float(r_hi["exterior_log2cpm"]), float(r_hi["interior_log2cpm"])],
                       s=15, facecolor=pcol, edgecolor="#FFFFFF", linewidths=0.35, zorder=5)

        ax.set_xlim(-0.28, 1.28)
        ax.set_ylim(1.6, 10.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Ext.\n(n={n_ext:,})", f"Int.\n(n={n_int:,})"], fontsize=4.4)
        ax.set_yticks([2, 4, 6, 8, 10])
        if idx_l % 2 == 0:
            ax.set_yticklabels(["2", "4", "6", "8", "10"], fontsize=4.55)
            ax.set_ylabel("log₂(CPM + 1)", fontsize=4.65, labelpad=1.2)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="x", length=1.4, pad=1.2)
        ax.tick_params(axis="y", length=1.4, pad=1.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#F1F5F9", lw=0.45, zorder=0)

        ax.text(0.5, 1.04, lin_lbl, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=4.8, fontweight="bold", color="#1E293B")
        ax.plot([0.08, 0.92], [1.015, 1.015], color=lin_col, lw=1.5, transform=ax.transAxes, clip_on=False)

    ax_cleg = cvs.add_axes_mm(4.5, 232.8 + y_off, 96.5, 9.5)
    ax_cleg.axis("off")
    handles = [
        mlines.Line2D([], [], color=pcol, marker="o", linestyle="-", lw=1.35, markersize=3.5, label=plbl)
        for _, plbl, pcol in BOUNDARY_PROGRAMS
    ] + [
        mlines.Line2D([], [], color="#334155", marker="o", linestyle="-", lw=1.3, markersize=3.4,
                      label="High- and intermediate-confidence cells (n shown)"),
        mlines.Line2D([], [], color="#64748B", marker="o", markerfacecolor="#FFFFFF", linestyle="--",
                      lw=0.85, markersize=3.1, label="All annotated cells"),
    ]
    ax_cleg.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=4.55,
                   handlelength=1.25, handletextpad=0.32, columnspacing=0.85, labelspacing=0.30)


def draw_panel_g(cvs: FigureCanvas, d: dict) -> None:
    y_off = 14.0
    cvs.text_mm(103.5, 166.8 + y_off, "g", fontsize=LABEL_PT, fontweight="bold", va="baseline", color="#111827")

    g_auc = d["g_auc"]
    g_p = d["g_p"]

    mod_keys = [m for m, _, _ in PANEL_G_ROWS]
    mod_labels = [lbl for _, lbl, _ in PANEL_G_ROWS]
    dom_keys = [dom for _, _, dom in PANEL_G_ROWS]
    col_keys = [c for c, _, _ in PANEL_G_COLS]
    col_labels = [lbl for _, lbl, _ in PANEL_G_COLS]
    col_groups = [grp for _, _, grp in PANEL_G_COLS]

    mat = g_auc.loc[mod_keys, col_keys].values.astype(float)
    n_rows, n_cols = mat.shape

    ax_x, ax_w = 135.4, 32.8
    ax = cvs.add_axes_mm(ax_x, 186.2 + y_off, ax_w, 46.2)
    cmap_g = CMAP_AUC.copy()
    cmap_g.set_bad(color="#E5E7EB")
    norm_auc = TwoSlopeNorm(vmin=0.0, vcenter=0.50, vmax=1.0)
    im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap_g, norm=norm_auc, interpolation="nearest")

    for r in range(n_rows):
        for c in range(n_cols):
            v = mat[r, c]
            if np.isnan(v):
                ax.text(c, r, "NA", ha="center", va="center", fontsize=4.4, color="#64748B")
            else:
                pv = g_p.loc[mod_keys[r], col_keys[c]]
                star = "*" if (pd.notna(pv) and float(pv) < 0.05) else ""
                txt_col = "#FFFFFF" if (v >= 0.78 or v <= 0.22) else "#1E293B"
                fw = "bold" if (mod_keys[r] == "Immune_Checkpoint_Signature" or star == "*") else "normal"
                ax.text(c, r, f"{v:.2f}{star}", ha="center", va="center", fontsize=4.8, color=txt_col, fontweight=fw)

    for r in range(n_rows - 1):
        ax.axhline(r + 0.5, color="#FFFFFF", lw=0.55)
    for c in range(n_cols - 1):
        if col_groups[c] == "pooled" and col_groups[c + 1] != "pooled":
            ax.axvline(c + 0.5, color="#1E293B", lw=1.15)
        elif col_groups[c] != col_groups[c + 1]:
            ax.axvline(c + 0.5, color="#475569", lw=0.75, linestyle="--")
        else:
            ax.axvline(c + 0.5, color="#FFFFFF", lw=0.55)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)

    xform = ax.get_xaxis_transform()
    grp_style = {"pooled": ("Pooled", "#1E293B"), "pMMR": ("pMMR cohorts", "#547693"), "dMMR": ("dMMR", "#83729C")}
    idx_s = 0
    while idx_s < n_cols:
        gtag = col_groups[idx_s]
        idx_e = idx_s
        while idx_e + 1 < n_cols and col_groups[idx_e + 1] == gtag:
            idx_e += 1
        b_txt, b_col = grp_style[gtag]
        x0, x1 = idx_s - 0.42, idx_e + 0.42
        ax.plot([x0, x1], [1.022, 1.022], color=b_col, lw=1.45, transform=xform, clip_on=False)
        ax.text(0.5 * (x0 + x1), 1.036, b_txt, ha="center", va="bottom",
                fontsize=4.75, fontweight="bold", color=b_col, transform=xform, clip_on=False)
        idx_s = idx_e + 1

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=4.65, rotation=48, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=10.8)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(mod_labels, fontsize=4.85)
    ax.tick_params(axis="y", length=0, pad=3.6)

    for tick_lbl, m in zip(ax.get_yticklabels(), mod_keys):
        if m == "Immune_Checkpoint_Signature":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#111827")
    for tick_lbl, ck in zip(ax.get_xticklabels(), col_keys):
        if ck in ("pMMR_pooled", "dMMR_pooled"):
            tick_lbl.set_fontweight("bold")

    ax_strip = cvs.add_axes_mm(ax_x - 1.3, 186.2 + y_off, 0.9, 46.2)
    ax_strip.set_xlim(0, 1)
    ax_strip.set_ylim(n_rows - 0.5, -0.5)
    ax_strip.axis("off")
    for r, dk in enumerate(dom_keys):
        ax_strip.add_patch(mpatches.Rectangle((0, r - 0.5), 1, 1, facecolor=DOMAIN_META[dk][1], edgecolor="none"))

    cax = cvs.add_axes_mm(ax_x - 1.3, 235.6 + y_off, ax_w + 1.3, 1.85)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.0, 0.25, 0.50, 0.75, 1.0])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=4.7, length=1.4, pad=0.9)
    cax.set_xlabel(
        "AUROC for treatment response (0–1 scale, centered at 0.50)\n* nominal two-sided P < 0.05",
        fontsize=4.6, labelpad=1.1,
    )


PANEL_LAYOUT = [
    ("A", draw_panel_a, 180.0, 51.2, 0.0, 0.0),
    ("B", draw_panel_b, 56.5, 69.5, 0.5, 51.2),
    ("C", draw_panel_c, 58.0, 73.0, 55.2, 51.2),
    ("D", draw_panel_d, 68.5, 73.0, 112.5, 51.2),
    ("E", draw_panel_e, 180.0, 52.5, 0.0, 124.0),
    ("F", draw_panel_f, 102.5, 84.0, 0.5, 176.0),
    ("G", draw_panel_g, 80.5, 84.0, 100.0, 176.0),
]


def build_figure4(data_dir: Path, tables_dir: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#475569", lw=0.5)
    inputs = load_spatial_inputs(data_dir, tables_dir)

    master = FigureCanvas(180.0, 260.0)
    for _, fn, *_ in PANEL_LAYOUT:
        fn(master, inputs)
    save_figure(master.fig, out_dir, "Figure4")

    sub_dir = out_dir / "subpanels"
    sub_dir.mkdir(parents=True, exist_ok=True)
    for letter, fn, w_mm, h_mm, ox_mm, oy_mm in PANEL_LAYOUT:
        sub = FigureCanvas(w_mm, h_mm, ox_mm, oy_mm)
        fn(sub, inputs)
        sub.fig.savefig(sub_dir / f"Figure4_{letter}.svg", format="svg", dpi=DEFAULT_DPI)
        plt.close(sub.fig)

    print(f"[fig4_spatial] saved {out_dir / 'Figure4.pdf'} and subpanels A-G")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 4 spatial immune microenvironment plate.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    build_figure4(args.data_dir, args.tables_dir, args.out_dir)


if __name__ == "__main__":
    main()
