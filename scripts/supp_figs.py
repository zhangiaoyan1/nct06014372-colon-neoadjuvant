#!/usr/bin/env python3
"""Supplementary Figures S1 and S2: Spatial QC, H&E registration, cross-scale GSEA, and 30-module external AUROC."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import Normalize, TwoSlopeNorm

from external_ici_stats import FIGS2D_30_MODULES, compute_external_auroc
from plot_utils import (
    CELLTYPE_13,
    CELLTYPE_COLOR,
    CMAP_AUC,
    CMAP_SPATIAL,
    FigureCanvas,
    IMMUNE_LINEAGES_6,
    PATIENT_META,
    apply_rcparams,
    open_spines,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[1]

MODULE_DISPLAY_30 = [
    ("Immune_Checkpoint_Signature", "Immune checkpoint-related signature", "#5B80A6"),
    ("H1_IFNG_Response", "IFN-γ response", "#5B80A6"),
    ("H1_TypeI_IFN_ISG", "Type I IFN / ISG", "#5B80A6"),
    ("H1_MHCI_Core", "MHC-I core", "#5B80A6"),
    ("H1_MHCI_APM_Proteasome", "MHC-I APM", "#5B80A6"),
    ("H1_Immunoproteasome_Split", "Immunoproteasome", "#5B80A6"),
    ("H1_MHCII_APM", "MHC-II APM", "#5B80A6"),
    ("H1_CXCL9_10_11", "CXCL9/10/11–CXCR3", "#5B80A6"),
    ("T_Cytotoxicity_TNK", "T/NK cytotoxicity", "#4E8774"),
    ("T_Abundance", "T cell abundance", "#4E8774"),
    ("T_Activation_Costim", "T activation & costimulation", "#4E8774"),
    ("T_Exhaustion_Dysfunction", "T exhaustion / dysfunction", "#4E8774"),
    ("H2_IGHG1", "IGHG1", "#B5748B"),
    ("H2_IGHA1_2", "IGHA1 / IGHA2", "#B5748B"),
    ("H2_Activating_FcgR", "Activating FcγR", "#B5748B"),
    ("H2_Complement_C1Q", "Complement C1q / C3", "#B5748B"),
    ("Mye_Phagocytosis", "Myeloid phagocytosis", "#7E9663"),
    ("Mye_ProInflam_Chemokine", "Pro-inflammatory myeloid", "#7E9663"),
    ("Mye_SPP1_TREM2_Suppressive", "SPP1 / TREM2 myeloid", "#7E9663"),
    ("Mye_Repair_Resolving", "Repair / resolving myeloid", "#7E9663"),
    ("H3_Lymphoid_Organogenesis", "Lymphoid organogenesis / TLS", "#83729C"),
    ("H3_mRegDC_Mature", "Mature mregDC", "#83729C"),
    ("H3_HEV_Signature", "High endothelial venule (HEV)", "#83729C"),
    ("H3_Pan_Endothelial", "Pan-endothelial", "#83729C"),
    ("H5_Angiogenesis", "Angiogenesis", "#83729C"),
    ("H4_myCAF_FAP", "FAP+ myCAF", "#C89F74"),
    ("H4_ECM_Collagen", "ECM & collagen", "#C89F74"),
    ("H5_Wound_Healing_Repair", "Wound healing & repair", "#C89F74"),
    ("H7_WNT_BetaCatenin", "WNT / β-catenin", "#B86B66"),
    ("CRC_Epithelial_Identity", "CRC epithelial identity", "#B86B66"),
]

GSEA_23_PATHWAYS = [
    ("REACTOME_TRANSLATION", "Translation", "Reactome"),
    ("HALLMARK_INTERFERON_GAMMA_RESPONSE", "IFN-γ response", "Hallmark"),
    ("HALLMARK_TNFA_SIGNALING_VIA_NFKB", "TNF-α signaling via NF-κB", "Hallmark"),
    ("HALLMARK_OXIDATIVE_PHOSPHORYLATION", "Oxidative phosphorylation", "Hallmark"),
    ("HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "Epithelial–mesenchymal transition", "Hallmark"),
    ("REACTOME_ANTIGEN_PROCESSING_CROSS_PRESENTATION", "Antigen cross-presentation", "Reactome"),
    ("HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "Unfolded protein response", "Hallmark"),
    ("REACTOME_CLASS_I_MHC_MEDIATED_ANTIGEN_PROCESSING_PRESENTATION", "MHC-I antigen presentation", "Reactome"),
    ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "IFN-α response", "Hallmark"),
    ("REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR", "BCR signaling", "Reactome"),
    ("REACTOME_TCR_SIGNALING", "TCR signaling", "Reactome"),
    ("HALLMARK_TGF_BETA_SIGNALING", "TGF-β signaling", "Hallmark"),
    ("REACTOME_FCGAMMA_RECEPTOR_FCGR_DEPENDENT_PHAGOCYTOSIS", "FcγR-dependent phagocytosis", "Reactome"),
    ("REACTOME_SIGNALING_BY_WNT", "Signaling by WNT", "Reactome"),
    ("HALLMARK_COMPLEMENT", "Complement cascade", "Hallmark"),
    ("REACTOME_MHC_CLASS_II_ANTIGEN_PRESENTATION", "MHC-II antigen presentation", "Reactome"),
    ("HALLMARK_ALLOGRAFT_REJECTION", "Allograft rejection", "Hallmark"),
    ("REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION", "ECM organization", "Reactome"),
    ("HALLMARK_ANGIOGENESIS", "Angiogenesis", "Hallmark"),
    ("HALLMARK_WNT_BETA_CATENIN_SIGNALING", "WNT / β-catenin signaling", "Hallmark"),
    ("HALLMARK_KRAS_SIGNALING_DN", "KRAS signaling (down)", "Hallmark"),
    ("REACTOME_DEFECTIVE_GALNT3_CAUSES_HFTC", "Mucin O-glycosylation (GALNT3)", "Reactome"),
    ("REACTOME_KERATINIZATION", "Epithelial keratinization", "Reactome"),
]


def build_supp_fig_s1(data_dir: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#334155", lw=0.55)
    sp_dir = data_dir / "spatial"
    hist_dir = sp_dir / "histology"

    cells = pd.read_csv(sp_dir / "single_cell_annotations.csv.gz")
    bins50 = pd.read_csv(sp_dir / "bins_50um_module_scores.tsv.gz", sep="\t")
    df_mk = pd.read_csv(sp_dir / "marker_enrichment_qc.tsv", sep="\t")
    he_bounds = pd.read_csv(hist_dir / "slide_bounds.tsv", sep="\t").set_index("patient")
    roi_bounds = pd.read_csv(hist_dir / "roi_bounds.tsv", sep="\t").set_index("patient")

    cvs = FigureCanvas(180.0, 246.0)
    pts = ["Pt1", "Pt2", "Pt3", "Pt4"]

    # Panel A: Single-cell UMI quantiles across confidence tiers
    cvs.text_mm(1.6, 5.6, "A", fontsize=10.5, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.2, 5.6, "Single-cell UMI depth by confidence", fontsize=6.3, fontweight="bold", va="baseline", color="#1E293B")

    conf_defs = [
        ("high", "High confidence", "#3D687A"),
        ("intermediate", "Intermediate confidence", "#6A9A95"),
        ("spatial_prior", "Spatial-prior-assisted", "#C89F74"),
        ("unresolved", "Unresolved / low confidence", "#CBD5E1"),
    ]
    ax_a = cvs.add_axes_mm(12.5, 9.8, 46.5, 29.0)
    open_spines(ax_a, color="#334155")
    ax_a.grid(axis="y", color="#F1F5F9", lw=0.45, zorder=0)

    offsets = [-0.27, -0.09, 0.09, 0.27]
    for p_idx, pt in enumerate(pts):
        sub_p = cells[cells["patient"] == pt]
        for t_idx, (tk, _, tcol) in enumerate(conf_defs):
            u_vals = sub_p[sub_p["confidence_tier"] == tk]["total_umi"].values
            q_raw = np.percentile(u_vals, [10, 25, 50, 75, 90])
            p10, p25, med, p75, p90 = [np.log10(max(1.0, float(v))) for v in q_raw]
            xp = p_idx + offsets[t_idx]
            ax_a.plot([xp, xp], [p10, p90], color="#475569", lw=0.65, zorder=2)
            ax_a.add_patch(mpatches.Rectangle(
                (xp - 0.070, p25), 0.140, max(0.03, p75 - p25),
                facecolor=tcol, edgecolor="#334155", linewidth=0.4, zorder=4,
            ))
            ax_a.scatter([xp], [med], s=5.2, facecolor="#FFFFFF", edgecolor="#1E293B", linewidths=0.45, zorder=5)

    ax_a.set_xlim(-0.52, 3.52)
    ax_a.set_ylim(0.75, 3.45)
    ax_a.set_yticks([1, 2, 3])
    ax_a.set_yticklabels(["10", "100", "1,000"], fontsize=4.95)
    ax_a.set_ylabel("UMIs / cell (log₁₀)", fontsize=5.25, labelpad=1.3)
    ax_a.set_xticks(np.arange(4))
    ax_a.set_xticklabels(["Pt1\n(pCR)", "Pt2\n(pCR)", "Pt3\n(Non-MPR)", "Pt4\n(Non-MPR)"], fontsize=4.6)
    ax_a.tick_params(axis="x", pad=1.4)

    ax_a_leg = cvs.add_axes_mm(3.0, 42.5, 59.5, 5.8)
    ax_a_leg.axis("off")
    ax_a_leg.legend(
        handles=[mpatches.Patch(facecolor=c, edgecolor="#334155", linewidth=0.35, label=l) for _, l, c in conf_defs],
        loc="center", ncol=2, frameon=False, fontsize=4.45, handlelength=0.85,
        columnspacing=0.8, labelspacing=0.25, handletextpad=0.3,
    )

    # Panel B: Canonical lineage marker fold enrichment
    cvs.text_mm(65.0, 5.6, "B", fontsize=10.5, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(69.6, 5.6, "Canonical lineage marker enrichment", fontsize=6.3, fontweight="bold", va="baseline", color="#1E293B")

    df_mk = df_mk[df_mk["celltype"] != "Malignant_Epithelial"].copy()
    name_map = {
        "Nonmalignant_Epithelial": ("Nonmalig. epi.", "#6C8EA4"),
        "Fibroblast": ("Fibroblast", "#C89F74"),
        "Smooth_Muscle_Mural": ("Smooth muscle", "#9E8B78"),
        "Endothelial": ("Endothelial", "#6A9A95"),
        "Immune_T": ("Immune T", "#4E8774"),
        "Immune_NK": ("Immune NK", "#3D687A"),
        "Immune_B": ("Immune B", "#83729C"),
        "Immune_Plasma": ("Immune plasma", "#B5748B"),
        "Immune_Myeloid": ("Immune myeloid", "#7E9663"),
        "Immune_Mast": ("Immune mast", "#C29B59"),
    }
    df_mk["lbl"] = df_mk["celltype"].map(lambda x: name_map[x][0])
    df_mk["col"] = df_mk["celltype"].map(lambda x: name_map[x][1])
    df_mk = df_mk.sort_values("fold_enrichment_cp10k", ascending=True).reset_index(drop=True)

    ax_b = cvs.add_axes_mm(82.5, 9.8, 33.5, 32.0)
    open_spines(ax_b, color="#334155")
    ax_b.grid(axis="x", color="#F1F5F9", lw=0.45, zorder=0)

    yb = np.arange(len(df_mk))
    fe_vals = df_mk["fold_enrichment_cp10k"].values.astype(float)
    ax_b.barh(yb, np.log10(fe_vals), height=0.64, color=df_mk["col"].values, edgecolor="none", alpha=0.88, zorder=3)
    for i_m, r_m in df_mk.iterrows():
        lv = np.log10(float(r_m["fold_enrichment_cp10k"]))
        ax_b.text(lv + 0.05, i_m, f"{r_m['fold_enrichment_cp10k']:.1f}×",
                  va="center", ha="left", fontsize=4.5, fontweight="bold", color="#334155", clip_on=False)

    ax_b.set_xlim(0, 2.90)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["1×", "10×", "100×"], fontsize=4.9)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(df_mk["lbl"], fontsize=4.8)
    ax_b.tick_params(axis="y", length=0, pad=1.8)
    ax_b.set_xlabel("Fold enrichment (in vs. out)", fontsize=5.0, labelpad=1.5)

    # Panel C: High- and intermediate-confidence immune cell composition
    cvs.text_mm(122.0, 5.6, "C", fontsize=10.5, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(126.4, 5.6, "High- & interm.-confidence immune cells", fontsize=5.85, fontweight="bold", va="baseline", color="#1E293B")

    imm_hi = cells[(cells["is_immune"] == 1) & (cells["confidence_tier"].isin(["high", "intermediate"]))]
    denom_hi = imm_hi.groupby("patient").size().to_dict()
    hi_counts = imm_hi.groupby(["patient", "celltype"]).size().unstack(fill_value=0)

    ax_c = cvs.add_axes_mm(140.2, 10.5, 26.5, 25.5)
    open_spines(ax_c, color="#334155")
    yc_pos = np.arange(4)[::-1]
    lefts = np.zeros(4)
    short_imm = {"Immune plasma": "Plasma", "Immune T": "T", "Immune myeloid": "Myeloid",
                 "Immune B": "B", "Immune NK": "NK", "Immune mast": "Mast"}
    for lk, col in IMMUNE_LINEAGES_6:
        vals = np.array([
            100.0 * float(hi_counts.loc[p, lk]) / denom_hi[p] if lk in hi_counts.columns else 0.0
            for p in pts
        ])
        ax_c.barh(yc_pos, vals, left=lefts, height=0.62, color=col, edgecolor="#FFFFFF", linewidth=0.35)
        lefts += vals

    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.55, 3.55)
    ax_c.set_yticks(yc_pos)
    ax_c.set_yticklabels([PATIENT_META[p]["full"] for p in pts], fontsize=4.8)
    ax_c.set_xticks([0, 50, 100])
    ax_c.set_xticklabels(["0", "50", "100%"], fontsize=4.85)
    ax_c.tick_params(axis="y", length=0, pad=1.8)

    for idx_p, p in enumerate(pts):
        ax_c.text(102.5, yc_pos[idx_p], f"n={denom_hi[p]:,}", va="center", ha="left",
                  fontsize=4.45, color="#475569", clip_on=False)

    ax_c_leg = cvs.add_axes_mm(127.0, 40.5, 51.0, 6.8)
    ax_c_leg.axis("off")
    ax_c_leg.legend(
        handles=[mpatches.Patch(facecolor=c, label=short_imm[lk]) for lk, c in IMMUNE_LINEAGES_6],
        loc="center", ncol=3, frameon=False, fontsize=4.7, handlelength=0.85,
        columnspacing=0.8, labelspacing=0.25, handletextpad=0.3,
    )

    # Panel D: Whole-slide H&E, 1.2 x 1.2 mm ROI crops, and single-cell centroid overlays
    cvs.text_mm(1.6, 52.8, "D", fontsize=10.5, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.2, 52.8, "Whole-slide H&E overview (dashed 1.2 × 1.2 mm ROI) and single-cell nuclear registration across Pt1–Pt4",
                fontsize=6.4, fontweight="bold", va="baseline", color="#1E293B")

    ws_w, ws_h = 36.8, 31.48
    roi_s = 33.4
    x_ws_cols = [18.2, 58.6, 99.0, 139.4]
    x_roi_cols = [x + 0.5 * (ws_w - roi_s) for x in x_ws_cols]
    y_ws, y_roi_he, y_roi_ov = 57.2, 90.4, 125.6

    cvs.text_mm(2.0, y_ws + 0.5 * ws_h, "Whole-slide\nH&E\n(overview)", fontsize=5.1, fontweight="bold", color="#334155", va="center", ha="left")
    cvs.text_mm(2.0, y_roi_he + 0.5 * roi_s, "High-mag\nH&E ROI\n(1.2×1.2 mm)", fontsize=5.1, fontweight="bold", color="#334155", va="center", ha="left")
    cvs.text_mm(2.0, y_roi_ov + 0.5 * roi_s, "H&E +\nsingle-cell\ncentroids", fontsize=5.1, fontweight="bold", color="#334155", va="center", ha="left")

    roi_layers = [
        ("Unresolved / low confidence", 0.55, 0.58, "#94A3B8", 0.08, 3),
        ("Epithelial uncertain", 0.88, 0.88, "#1E293B", 0.10, 4),
        ("Smooth muscle / mural", 0.92, 0.88, "#1E293B", 0.10, 4),
        ("Fibroblast", 0.92, 0.88, "#1E293B", 0.10, 4),
        ("Nonmalignant epithelial", 0.96, 0.90, "#1E293B", 0.11, 5),
        ("Malignant epithelial", 0.96, 0.90, "#1E293B", 0.11, 5),
        ("Endothelial", 1.12, 0.92, "#1E293B", 0.12, 6),
        ("Immune plasma", 1.22, 0.94, "#111827", 0.12, 7),
        ("Immune myeloid", 1.22, 0.94, "#111827", 0.12, 7),
        ("Immune T", 1.28, 0.95, "#111827", 0.12, 8),
        ("Immune B", 1.28, 0.95, "#111827", 0.12, 8),
        ("Immune NK", 1.55, 0.96, "#111827", 0.14, 9),
        ("Immune mast", 1.65, 0.96, "#111827", 0.14, 9),
    ]

    for idx_p, pt in enumerate(pts):
        hb = he_bounds.loc[pt]
        rb = roi_bounds.loc[pt]
        sub_cb = cells[cells["patient"] == pt]
        sub_50 = bins50[bins50["patient"] == pt]

        xmin_u = min(float(sub_cb["x_um"].min()), float(sub_50["x"].min()))
        xmax_u = max(float(sub_cb["x_um"].max()), float(sub_50["x"].max()))
        ymin_u = min(float(sub_cb["y_um"].min()), float(sub_50["y"].min()))
        ymax_u = max(float(sub_cb["y_um"].max()), float(sub_50["y"].max()))
        cx, cy = 0.5 * (xmin_u + xmax_u), 0.5 * (ymin_u + ymax_u)

        ws_img = Image.open(hist_dir / hb["png_filename"])
        ax_ws = cvs.add_axes_mm(x_ws_cols[idx_p], y_ws, ws_w, ws_h)
        ax_ws.set_facecolor("#FFFFFF")
        ax_ws.imshow(
            ws_img,
            extent=[float(hb["xmin_um"]), float(hb["xmax_um"]), float(hb["ymax_um"]), float(hb["ymin_um"])],
            interpolation="lanczos", zorder=2,
        )
        ax_ws.set_xlim(cx - 4500.0, cx + 4500.0)
        ax_ws.set_ylim(cy + 3850.0, cy - 3850.0)
        ax_ws.set_aspect("equal", adjustable="box")
        ax_ws.set_xticks([])
        ax_ws.set_yticks([])
        for sp in ax_ws.spines.values():
            sp.set_linewidth(0.45)
            sp.set_edgecolor("#CBD5E1")

        r_xmin, r_xmax = float(rb["xmin_um"]), float(rb["xmax_um"])
        r_ymin, r_ymax = float(rb["ymin_um"]), float(rb["ymax_um"])
        ax_ws.add_patch(mpatches.Rectangle(
            (r_xmin, r_ymin), r_xmax - r_xmin, r_ymax - r_ymin,
            fill=False, edgecolor="#FFFFFF", linewidth=1.7, zorder=8,
        ))
        ax_ws.add_patch(mpatches.Rectangle(
            (r_xmin, r_ymin), r_xmax - r_xmin, r_ymax - r_ymin,
            fill=False, edgecolor="#111827", linewidth=0.85, linestyle="--", zorder=9,
        ))

        xl_ws = cx - 4500.0 + 380.0
        yb_ws = cy + 3850.0 - 350.0
        ax_ws.plot([xl_ws, xl_ws + 1000.0], [yb_ws, yb_ws], color="#FFFFFF", lw=2.3, solid_capstyle="butt", zorder=9)
        ax_ws.plot([xl_ws, xl_ws + 1000.0], [yb_ws, yb_ws], color="#1E293B", lw=1.2, solid_capstyle="butt", zorder=10)
        if idx_p == 0:
            ax_ws.text(xl_ws + 500.0, yb_ws - 220.0, "1 mm", ha="center", va="bottom",
                       fontsize=4.65, fontweight="bold", color="#1E293B",
                       bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85), zorder=10)

        ax_ws.text(0.0, 1.038, PATIENT_META[pt]["full"], transform=ax_ws.transAxes,
                   ha="left", va="bottom", fontsize=5.6, fontweight="bold", color=PATIENT_META[pt]["color"])
        ax_ws.text(1.0, 1.038, f"n = {len(sub_cb):,}", transform=ax_ws.transAxes,
                   ha="right", va="bottom", fontsize=4.8, color="#64748B")

        roi_img = Image.open(hist_dir / rb["roi_png_filename"])
        ax_r1 = cvs.add_axes_mm(x_roi_cols[idx_p], y_roi_he, roi_s, roi_s)
        ax_r1.imshow(roi_img, extent=[r_xmin, r_xmax, r_ymax, r_ymin], interpolation="lanczos", zorder=2)
        ax_r1.set_xlim(r_xmin, r_xmax)
        ax_r1.set_ylim(r_ymax, r_ymin)
        ax_r1.set_aspect("equal", adjustable="box")
        ax_r1.set_xticks([])
        ax_r1.set_yticks([])
        for sp in ax_r1.spines.values():
            sp.set_linewidth(0.5)
            sp.set_edgecolor("#94A3B8")

        sx0, sy0 = r_xmin + 55.0, r_ymax - 55.0
        ax_r1.plot([sx0, sx0 + 250.0], [sy0, sy0], color="#FFFFFF", lw=2.3, solid_capstyle="butt", zorder=8)
        ax_r1.plot([sx0, sx0 + 250.0], [sy0, sy0], color="#111827", lw=1.2, solid_capstyle="butt", zorder=9)
        if idx_p == 0:
            ax_r1.text(sx0 + 125.0, sy0 - 28.0, "250 μm", ha="center", va="bottom",
                       fontsize=4.5, fontweight="bold", color="#111827",
                       bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85), zorder=9)

        ax_r2 = cvs.add_axes_mm(x_roi_cols[idx_p], y_roi_ov, roi_s, roi_s)
        ax_r2.set_facecolor("#FFFFFF")
        ax_r2.imshow(roi_img, extent=[r_xmin, r_xmax, r_ymax, r_ymin], alpha=0.52, interpolation="lanczos", zorder=2)

        sub_roi = sub_cb[
            (sub_cb["x_um"] >= r_xmin) & (sub_cb["x_um"] <= r_xmax)
            & (sub_cb["y_um"] >= r_ymin) & (sub_cb["y_um"] <= r_ymax)
        ]
        for cat_lbl, pt_sz, al_v, ec_col, ew_v, z_v in roi_layers:
            g = sub_roi[sub_roi["celltype"] == cat_lbl]
            if len(g) == 0:
                continue
            ax_r2.scatter(
                g["x_um"], g["y_um"], s=pt_sz, facecolor=CELLTYPE_COLOR[cat_lbl],
                edgecolors=ec_col, linewidths=ew_v, alpha=al_v, rasterized=True, zorder=z_v,
            )

        ax_r2.set_xlim(r_xmin, r_xmax)
        ax_r2.set_ylim(r_ymax, r_ymin)
        ax_r2.set_aspect("equal", adjustable="box")
        ax_r2.set_xticks([])
        ax_r2.set_yticks([])
        for sp in ax_r2.spines.values():
            sp.set_linewidth(0.5)
            sp.set_edgecolor("#94A3B8")

        ax_r2.plot([sx0, sx0 + 250.0], [sy0, sy0], color="#FFFFFF", lw=2.3, solid_capstyle="butt", zorder=11)
        ax_r2.plot([sx0, sx0 + 250.0], [sy0, sy0], color="#111827", lw=1.2, solid_capstyle="butt", zorder=12)

        n_imm_r = int(rb["n_immune_cells_in_roi"])
        ax_r2.text(
            0.98, 0.025, f"ROI n={len(sub_roi):,} (imm={n_imm_r:,})",
            transform=ax_r2.transAxes, ha="right", va="bottom", fontsize=4.35, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.86), zorder=12,
        )

    ax_eleg = cvs.add_axes_mm(12.0, 160.2, 165.0, 5.8)
    ax_eleg.axis("off")
    ax_eleg.legend(
        handles=[mpatches.Patch(facecolor=c, edgecolor="#334155", linewidth=0.25, label=l) for l, c in CELLTYPE_13],
        loc="center", ncol=7, frameon=False, fontsize=4.45, handlelength=0.85, handleheight=0.70,
        columnspacing=0.80, labelspacing=0.26, handletextpad=0.32,
    )

    # Panel E: Whole-section 50-um functional program maps across Pt1-Pt4
    cvs.text_mm(1.6, 170.2, "E", fontsize=10.5, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.2, 170.2, "Whole-section 50-μm in situ functional program maps across Pt1–Pt4",
                fontsize=6.4, fontweight="bold", va="baseline", color="#1E293B")

    mod_rows = [
        ("mhci_core_z", "MHC-I\ncore"),
        ("ifng_response_z", "IFN-γ\nresponse"),
        ("lymphoid_tls_z", "Lymphoid /\nTLS"),
    ]
    mw, mh = 25.4, 21.73
    mx_cols = [22.0, 59.8, 97.6, 135.4]
    my_rows = [174.6, 197.6, 220.6]
    norm_sp = Normalize(vmin=-0.6, vmax=1.8)

    for r_i, (m_col, m_lbl) in enumerate(mod_rows):
        cvs.text_mm(2.0, my_rows[r_i] + 0.5 * mh, m_lbl, fontsize=5.15, fontweight="bold", color="#1E293B", va="center", ha="left")
        for c_i, pt in enumerate(pts):
            sub_p = bins50[bins50["patient"] == pt]
            sub_cb = cells[cells["patient"] == pt]
            xmin_u = min(float(sub_cb["x_um"].min()), float(sub_p["x"].min()))
            xmax_u = max(float(sub_cb["x_um"].max()), float(sub_p["x"].max()))
            ymin_u = min(float(sub_cb["y_um"].min()), float(sub_p["y"].min()))
            ymax_u = max(float(sub_cb["y_um"].max()), float(sub_p["y"].max()))
            cx, cy = 0.5 * (xmin_u + xmax_u), 0.5 * (ymin_u + ymax_u)

            ax = cvs.add_axes_mm(mx_cols[c_i], my_rows[r_i], mw, mh)
            ax.set_xlim(cx - 4500.0, cx + 4500.0)
            ax.set_ylim(cy + 3850.0, cy - 3850.0)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#FAFAFA")
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
                sp.set_edgecolor("#CBD5E1")

            vals = np.clip(sub_p[m_col].values.astype(float), -0.6, 1.8)
            order = np.argsort(vals)
            ax.scatter(sub_p["x"].values[order], sub_p["y"].values[order], s=0.38, c=vals[order],
                       cmap=CMAP_SPATIAL, norm=norm_sp, marker="s", linewidths=0, rasterized=True)

            xl = cx - 4500.0 + 380.0
            yb_s = cy + 3850.0 - 350.0
            ax.plot([xl, xl + 1000.0], [yb_s, yb_s], color="#1E293B", lw=1.05)
            if r_i == 2 and c_i == 0:
                ax.text(xl + 500.0, yb_s - 240.0, "1 mm", ha="center", va="bottom", fontsize=4.4, fontweight="bold")
            if r_i == 0:
                ax.set_title(PATIENT_META[pt]["full"], fontsize=5.4, fontweight="bold", color=PATIENT_META[pt]["color"], pad=1.8)

    cax = cvs.add_axes_mm(165.5, 183.5, 2.2, 48.0)
    sm = plt.cm.ScalarMappable(cmap=CMAP_SPATIAL, norm=norm_sp)
    cb = plt.colorbar(sm, cax=cax, orientation="vertical", ticks=[-0.5, 0.0, 0.5, 1.0, 1.5])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=4.8, length=1.4, pad=1.1)
    cax.set_ylabel("50-μm Z-score", fontsize=5.1, labelpad=1.8)

    save_figure(cvs.fig, out_dir, "Supplementary_Figure_S1")
    print(f"[supp_figs] saved {out_dir / 'Supplementary_Figure_S1.pdf'}")


def draw_s2_panel_d(cvs: FigureCanvas, g_auc: pd.DataFrame, g_p: pd.DataFrame) -> None:
    cvs.text_mm(1.8, 122.0, "D", fontsize=11.0, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.8, 122.0, "Pretreatment external CRC ICI response AUROC across 30 transcriptional programs",
                fontsize=7.0, fontweight="bold", va="baseline", color="#1E293B")

    col_defs = [
        ("pMMR_pooled", "pMMR pooled (n=57)"),
        ("dMMR_pooled", "dMMR pooled (n=24)"),
        ("GSE235919", "GSE235919 (n=34)"),
        ("GSE289583", "GSE289583 (n=8)"),
        ("GSE236581_pMMR", "GSE236581 pMMR (n=6)"),
        ("GSE179351", "GSE179351 (n=9)"),
        ("GSE236581_dMMR", "GSE236581 dMMR (n=14)"),
    ]
    ck_list = [c for c, _ in col_defs]
    cl_list = [l for _, l in col_defs]
    mk_list = [m for m, _, _ in MODULE_DISPLAY_30]
    ml_list = [l for _, l, _ in MODULE_DISPLAY_30]
    mc_list = [c for _, _, c in MODULE_DISPLAY_30]

    mat_t = g_auc.loc[mk_list, ck_list].values.astype(float).T
    ax_d = cvs.add_axes_mm(34.5, 131.5, 141.5, 36.0)
    cmap_d = CMAP_AUC.copy()
    cmap_d.set_bad("#E5E7EB")
    norm_auc = TwoSlopeNorm(vmin=0.0, vcenter=0.50, vmax=1.0)
    im_d = ax_d.imshow(np.ma.masked_invalid(mat_t), aspect="auto", cmap=cmap_d, norm=norm_auc, interpolation="nearest")

    nr, nc = mat_t.shape
    for r_i in range(nr):
        for c_i in range(nc):
            v = mat_t[r_i, c_i]
            if np.isnan(v):
                ax_d.text(c_i, r_i, "NA", ha="center", va="center", fontsize=3.9, color="#64748B")
            else:
                pv = g_p.loc[mk_list[c_i], ck_list[r_i]]
                st = "*" if (pd.notna(pv) and float(pv) < 0.05) else ""
                tc = "#FFFFFF" if (v >= 0.78 or v <= 0.22) else "#1E293B"
                ax_d.text(c_i, r_i, f"{v:.2f}{st}", ha="center", va="center",
                          fontsize=4.05, fontweight="bold" if st == "*" else "normal", color=tc)

    for r_i in range(nr - 1):
        if r_i == 1:
            ax_d.axhline(r_i + 0.5, color="#1E293B", lw=1.0)
        elif r_i == 5:
            ax_d.axhline(r_i + 0.5, color="#475569", lw=0.7, linestyle="--")
        else:
            ax_d.axhline(r_i + 0.5, color="#FFFFFF", lw=0.45)
    for c_i in range(nc - 1):
        if mc_list[c_i] != mc_list[c_i + 1]:
            ax_d.axvline(c_i + 0.5, color="#334155", lw=0.7)
        else:
            ax_d.axvline(c_i + 0.5, color="#FFFFFF", lw=0.35)

    ax_d.set_yticks(np.arange(nr))
    ax_d.set_yticklabels(cl_list, fontsize=5.1)
    for idx_y, tl in enumerate(ax_d.get_yticklabels()):
        if idx_y in (0, 1):
            tl.set_fontweight("bold")
    ax_d.tick_params(axis="y", length=0, pad=2.5)

    ax_d.set_xticks(np.arange(nc))
    ax_d.set_xticklabels(ml_list, fontsize=4.65, rotation=52, ha="right", rotation_mode="anchor")
    for idx_x, tl in enumerate(ax_d.get_xticklabels()):
        if mk_list[idx_x] == "Immune_Checkpoint_Signature":
            tl.set_fontweight("bold")
    ax_d.tick_params(axis="x", length=1.5, pad=1.2)

    ax_dstrip = cvs.add_axes_mm(34.5, 129.6, 141.5, 1.3)
    ax_dstrip.set_xlim(-0.5, nc - 0.5)
    ax_dstrip.set_ylim(0, 1)
    ax_dstrip.axis("off")
    for c_i, dcol in enumerate(mc_list):
        ax_dstrip.add_patch(mpatches.Rectangle((c_i - 0.5, 0), 1, 1, facecolor=dcol, edgecolor="none"))

    cax_d = cvs.add_axes_mm(57.0, 200.5, 66.0, 2.1)
    cb_d = plt.colorbar(im_d, cax=cax_d, orientation="horizontal", ticks=[0.0, 0.25, 0.50, 0.75, 1.0])
    cb_d.outline.set_linewidth(0.4)
    cax_d.tick_params(labelsize=5.0, length=1.5, pad=1.0)
    cax_d.set_xlabel(
        "AUROC for treatment response (0–1 scale, centered at 0.50; * nominal two-sided P < 0.05; NA = insufficient common genes)",
        fontsize=5.0, labelpad=1.4,
    )


def build_supp_fig_s2(data_dir: Path, tables_dir: Path, out_dir: Path) -> None:
    apply_rcparams(edge_color="#334155", lw=0.55)
    sp_dir = data_dir / "spatial"
    cvs = FigureCanvas(180.0, 212.0)

    # Panel A: 50-um stromal-vascular Hallmark & Reactome GSEA
    cvs.text_mm(1.8, 6.2, "A", fontsize=11.0, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.8, 6.2, "50-μm stromal–vascular GSEA (pCR vs. Non-MPR)", fontsize=7.0, fontweight="bold", va="baseline", color="#1E293B")

    gsea_50 = pd.read_csv(sp_dir / "gsea_50um_stromal.tsv.gz", sep="\t").set_index("pathway_name")
    rows_g = [
        {"label": pl, "db": dbs, "NES": float(gsea_50.loc[pk, "NES"])}
        for pk, pl, dbs in GSEA_23_PATHWAYS
    ]
    df_g = pd.DataFrame(rows_g).sort_values("NES", ascending=True).reset_index(drop=True)

    ax_a = cvs.add_axes_mm(42.5, 11.2, 46.0, 56.5)
    open_spines(ax_a, color="#334155")
    ax_a.axvline(0.0, color="#64748B", lw=0.6, linestyle="--", zorder=1)
    for i, rw in df_g.iterrows():
        nes = rw["NES"]
        col = "#487A6C" if nes > 0 else "#B86B66"
        ax_a.plot([0, nes], [i, i], color=col, lw=1.35, zorder=2)
        mk = "o" if rw["db"] == "Hallmark" else "D"
        ax_a.scatter([nes], [i], s=14, color=col, marker=mk, edgecolors="#FFFFFF", linewidths=0.35, zorder=4)

    ax_a.set_yticks(np.arange(len(df_g)))
    ax_a.set_yticklabels(df_g["label"], fontsize=4.85)
    ax_a.tick_params(axis="y", length=0, pad=2.0)
    ax_a.set_xlim(-2.85, 4.05)
    ax_a.set_ylim(-0.7, len(df_g) - 0.3)
    ax_a.set_xticks([-2, 0, 2, 4])
    ax_a.set_xticklabels(["−2", "0", "2", "4"], fontsize=5.2)
    ax_a.set_xlabel("Normalized enrichment score (NES)", fontsize=5.4, labelpad=1.6)
    ax_a.legend(
        handles=[
            mlines.Line2D([], [], color="#334155", marker="o", linestyle="None", markersize=3.6, label="Hallmark"),
            mlines.Line2D([], [], color="#334155", marker="D", linestyle="None", markersize=3.5, label="Reactome"),
        ],
        loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=4.8,
    )

    # Panel B: Cross-scale GSEA concordance
    cvs.text_mm(95.0, 6.2, "B", fontsize=11.0, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(100.2, 6.2, "Single-cell vs. 50-μm stromal–vascular GSEA concordance", fontsize=7.0, fontweight="bold", va="baseline", color="#1E293B")

    gsea_ct = pd.read_csv(sp_dir / "gsea_singlecell_stromal.tsv.gz", sep="\t")
    sub_comb = gsea_ct[gsea_ct["contrast"] == "Stromal_Vascular_Combined"].dropna(subset=["NES", "nes_50um_stromal"]).copy()

    ax_b = cvs.add_axes_mm(107.0, 12.0, 68.0, 55.5)
    open_spines(ax_b, color="#334155")
    ax_b.axhline(0.0, color="#CBD5E1", lw=0.5, linestyle="--", zorder=1)
    ax_b.axvline(0.0, color="#CBD5E1", lw=0.5, linestyle="--", zorder=1)
    ax_b.plot([-3.5, 4.0], [-3.5, 4.0], color="#94A3B8", lw=0.75, linestyle=":", zorder=2)

    hm_mask = sub_comb["database"].astype(str).str.contains("HALLMARK", case=False)
    ax_b.scatter(
        sub_comb.loc[~hm_mask, "nes_50um_stromal"], sub_comb.loc[~hm_mask, "NES"],
        s=6.5, facecolor="#89ACC2", edgecolor="none", alpha=0.42, rasterized=True, label="Reactome (n = 1,052)", zorder=3,
    )
    ax_b.scatter(
        sub_comb.loc[hm_mask, "nes_50um_stromal"], sub_comb.loc[hm_mask, "NES"],
        s=15.0, facecolor="#487A6C", edgecolor="#FFFFFF", linewidths=0.3, alpha=0.90, label="Hallmark (n = 50)", zorder=5,
    )
    ax_b.text(
        0.04, 0.94,
        "Stromal–vascular single-cell GSEA\nPearson r = 0.948  (Spearman ρ = 0.966)\n97.3% directional concordance (1,102 sets)\nFibroblast GSEA: Pearson r = 0.907",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=4.95, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.5),
    )
    ax_b.set_xlim(-3.4, 4.1)
    ax_b.set_ylim(-3.4, 4.1)
    ax_b.set_xlabel("50-μm stromal–vascular GSEA NES", fontsize=5.4, labelpad=1.6)
    ax_b.set_ylabel("Single-cell stromal–vascular GSEA NES", fontsize=5.4, labelpad=1.8)
    ax_b.tick_params(labelsize=5.1)
    ax_b.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=4.85)

    # Panel C: Composition-standardized stromal-vascular transcriptional differences
    cvs.text_mm(1.8, 78.5, "C", fontsize=11.0, fontweight="bold", va="baseline", color="#111827")
    cvs.text_mm(6.8, 78.5, "Composition-standardized stromal–vascular differences across confidence subsets (pCR vs. Non-MPR)",
                fontsize=7.0, fontweight="bold", va="baseline", color="#1E293B")

    dumb = pd.read_csv(sp_dir / "stromal_composition_standardized.tsv", sep="\t").set_index("module_id")
    e_progs = [
        ("H1_MHCI_Core", "MHC-I core"),
        ("H1_MHCI_APM_Proteasome", "MHC-I APM"),
        ("H1_Immunoproteasome_Split", "Immunoproteasome"),
        ("H1_IFNG_Response", "IFN-γ response"),
        ("T_Cytotoxicity_TNK", "T/NK cytotoxicity"),
        ("H2_Complement_C1Q", "Complement C1q/C3"),
        ("Immune_Checkpoint_Signature", "Immune checkpoint-related signature"),
    ]

    ax_c = cvs.add_axes_mm(43.5, 86.2, 88.5, 25.0)
    open_spines(ax_c, color="#334155")
    ax_c.axvline(0.0, color="#64748B", lw=0.6, linestyle="--", zorder=1)

    for i_p, (mk, _) in enumerate(e_progs):
        r = dumb.loc[mk]
        v50 = float(r["diff_50um"])
        va_u, va_w1 = float(r["diff_all_unadj"]), float(r["diff_all_w1"])
        vt_u, vt_w1, vt_w2 = float(r["diff_hi_unadj"]), float(r["diff_hi_w1"]), float(r["diff_hi_w2"])

        if i_p < len(e_progs) - 1:
            ax_c.axhline(i_p + 0.5, color="#F1F5F9", lw=0.55, zorder=0)

        ya, yt = i_p - 0.16, i_p + 0.16
        ax_c.plot([va_u, va_w1], [ya, ya], color="#6C8EA4", lw=1.2, zorder=3)
        ax_c.scatter([va_u], [ya], s=14, facecolor="#FFFFFF", edgecolor="#6C8EA4", linewidths=0.8, zorder=4)
        ax_c.scatter([va_w1], [ya], s=17, facecolor="#6C8EA4", edgecolor="#FFFFFF", linewidths=0.35, zorder=5)

        pcol = "#487A6C" if i_p < 4 else ("#9E8B78" if i_p < 6 else "#83729C")
        ax_c.plot([vt_u, vt_w1], [yt, yt], color=pcol, lw=1.6, zorder=4)
        ax_c.scatter([vt_u], [yt], s=16, facecolor="#FFFFFF", edgecolor=pcol, linewidths=0.9, zorder=5)
        ax_c.scatter([vt_w1], [yt], s=25, facecolor=pcol, edgecolor="#1E293B", linewidths=0.45, zorder=6)
        ax_c.scatter([vt_w2], [yt], s=14, marker="^", facecolor="#F8FAFC", edgecolor="#475569", linewidths=0.65, zorder=5)
        ax_c.scatter([v50], [i_p], s=16, marker="D", facecolor="#F5E1D3", edgecolor="#963A34", linewidths=0.65, zorder=6)

    ax_c.set_xlim(-0.12, 1.18)
    ax_c.set_ylim(len(e_progs) - 0.48, -0.52)
    ax_c.set_yticks(np.arange(len(e_progs)))
    ax_c.set_yticklabels([l for _, l in e_progs], fontsize=5.0)
    for tl in ax_c.get_yticklabels():
        if tl.get_text() == "Immune checkpoint-related signature":
            tl.set_fontweight("bold")
    ax_c.tick_params(axis="y", length=0, pad=3.2)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_xticklabels(["0.00", "+0.25", "+0.50", "+0.75", "+1.00"], fontsize=4.9)
    ax_c.set_xlabel("pCR − Non-MPR Δ mean log₂(CPM + 1) in stromal–vascular compartment", fontsize=5.0, labelpad=1.5)

    ax_cleg = cvs.add_axes_mm(18.0, 79.8, 114.0, 5.6)
    ax_cleg.axis("off")
    ax_cleg.legend(
        handles=[
            mlines.Line2D([], [], color="#963A34", marker="D", markerfacecolor="#F5E1D3", linestyle="None", markersize=3.6, label="50-μm stromal–vascular"),
            mlines.Line2D([], [], color="#6C8EA4", marker="o", markerfacecolor="#FFFFFF", linestyle="-", lw=1.0, markersize=3.4, label="Unadjusted (all annotated)"),
            mlines.Line2D([], [], color="#6C8EA4", marker="o", markerfacecolor="#6C8EA4", linestyle="-", lw=1.0, markersize=3.6, label="UMI-weighted (all annotated)"),
            mlines.Line2D([], [], color="#487A6C", marker="o", markerfacecolor="#FFFFFF", linestyle="-", lw=1.3, markersize=3.5, label="Unadjusted (high/interm.-conf. cells)"),
            mlines.Line2D([], [], color="#487A6C", marker="o", markerfacecolor="#487A6C", markeredgecolor="#1E293B", linestyle="-", lw=1.3, markersize=4.0, label="UMI-weighted (high/interm.-conf. cells)"),
            mlines.Line2D([], [], color="#475569", marker="^", markerfacecolor="#F8FAFC", linestyle="None", markersize=3.5, label="Equal-weight (high/interm.-conf. cells)"),
        ],
        loc="center left", ncol=3, frameon=False, fontsize=4.35,
        handlelength=1.05, handletextpad=0.3, columnspacing=0.85, labelspacing=0.26,
    )

    ax_ctbl = cvs.add_axes_mm(134.0, 86.2, 43.5, 25.0)
    ax_ctbl.set_xlim(0, 1)
    ax_ctbl.set_ylim(len(e_progs) - 0.48, -0.52)
    ax_ctbl.axis("off")
    ax_ctbl.text(0.16, -0.68, "50-μm Δ", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#475569", clip_on=False)
    ax_ctbl.text(0.50, -0.68, "Weighted Δ", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#1E293B", clip_on=False)
    ax_ctbl.text(0.84, -0.68, "Retained", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#1E293B", clip_on=False)
    for i_p, (mk, _) in enumerate(e_progs):
        r = dumb.loc[mk]
        v50, vw1, ret = float(r["diff_50um"]), float(r["diff_hi_w1"]), float(r["retained_hi_vs_50um_pct"])
        bg = "#E6F0EC" if i_p < 4 else ("#F1F5F9" if i_p < 6 else "#F3EFF6")
        fg = "#2F5E51" if i_p < 4 else ("#475569" if i_p < 6 else "#6B5A82")
        ax_ctbl.text(0.16, i_p, f"{v50:+.2f}", ha="center", va="center", fontsize=4.75, color="#475569")
        ax_ctbl.text(0.50, i_p, f"{vw1:+.2f}", ha="center", va="center", fontsize=4.8, fontweight="bold", color=fg)
        ax_ctbl.text(0.84, i_p, f"{ret:.1f}%", ha="center", va="center", fontsize=4.65, fontweight="bold", color=fg,
                     bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor="none"))

    # Panel D: 30-module external CRC ICI AUROC heatmap
    auc_path = tables_dir / "figs2d_30programs_auroc.tsv"
    p_path = tables_dir / "figs2d_30programs_nominal_p.tsv"
    if auc_path.is_file() and p_path.is_file():
        g_auc = pd.read_csv(auc_path, sep="\t").set_index("module_id")
        g_p = pd.read_csv(p_path, sep="\t").set_index("module_id")
    else:
        _, auc_w, p_w, _ = compute_external_auroc(data_dir)
        g_auc = auc_w.set_index("module_id").loc[FIGS2D_30_MODULES]
        g_p = p_w.set_index("module_id").loc[FIGS2D_30_MODULES]

    draw_s2_panel_d(cvs, g_auc, g_p)
    save_figure(cvs.fig, out_dir, "Supplementary_Figure_S2")
    print(f"[supp_figs] saved {out_dir / 'Supplementary_Figure_S2.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S1 and S2.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--skip-s1", action="store_true")
    args = parser.parse_args()

    if not args.skip_s1:
        build_supp_fig_s1(args.data_dir, args.out_dir)
    build_supp_fig_s2(args.data_dir, args.tables_dir, args.out_dir)


if __name__ == "__main__":
    main()
