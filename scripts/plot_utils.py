from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1.0 / 25.4
DEFAULT_DPI = 600

CLINICAL_PALETTE = {
    "cohort_a_fill": "#6892AD",
    "cohort_a_edge": "#426880",
    "cohort_a_wash": "#DCE8F0",
    "cohort_b_fill": "#6FA695",
    "cohort_b_edge": "#427565",
    "cohort_b_wash": "#DAEBE4",
    "dark": "#1E2933",
    "mid": "#475569",
    "muted": "#94A3B8",
    "trg0": "#487A6C",
    "trg1": "#8AB8A8",
    "trg2": "#DFC49B",
    "trg3": "#C87D76",
    "ypT4": "#9E504B",
    "ccr": "#8C7BAE",
    "c2_pr": "#5A8CA8",
    "c2_sd": "#D8C39E",
    "c2_pd": "#C4746E",
    "ct2": "#C6D4E1",
    "ct3": "#7F9EB2",
    "ct4": "#4B6B82",
    "cn_neg": "#C6D4E1",
    "cn_pos": "#62839A",
    "cn_unk": "#CBD5E1",
}

PATIENT_META = {
    "Pt1": {"label": "Pt1", "resp": "pCR", "full": "Pt1 (pCR)", "color": "#487A6C"},
    "Pt2": {"label": "Pt2", "resp": "pCR", "full": "Pt2 (pCR)", "color": "#547693"},
    "Pt3": {"label": "Pt3", "resp": "Non-MPR", "full": "Pt3 (Non-MPR)", "color": "#A66356"},
    "Pt4": {"label": "Pt4", "resp": "Non-MPR", "full": "Pt4 (Non-MPR)", "color": "#9B5658"},
}

CELLTYPE_13 = [
    ("Malignant epithelial", "#B86B66"),
    ("Nonmalignant epithelial", "#6C8EA4"),
    ("Epithelial uncertain", "#A7BBC7"),
    ("Fibroblast", "#C89F74"),
    ("Smooth muscle / mural", "#9E8B78"),
    ("Endothelial", "#6A9A95"),
    ("Immune T", "#4E8774"),
    ("Immune NK", "#3D687A"),
    ("Immune B", "#83729C"),
    ("Immune plasma", "#B5748B"),
    ("Immune myeloid", "#7E9663"),
    ("Immune mast", "#C29B59"),
    ("Unresolved / low confidence", "#DADDE2"),
]
CELLTYPE_COLOR = dict(CELLTYPE_13)

MAJOR_LINEAGES_7 = [
    ("Malignant epithelial", "Malignant epi.", "#B86B66"),
    ("Nonmalignant epithelial", "Nonmalignant epi.", "#6C8EA4"),
    ("Uncertain epithelial", "Uncertain epi.", "#A7BBC7"),
    ("Stromal", "Stromal", "#C89F74"),
    ("Vascular", "Vascular", "#6A9A95"),
    ("Immune", "Immune", "#83729C"),
    ("Unresolved / low confidence", "Unresolved / low confidence", "#DADDE2"),
]

IMMUNE_LINEAGES_6 = [
    ("Immune plasma", "#B5748B"),
    ("Immune T", "#4E8774"),
    ("Immune myeloid", "#7E9663"),
    ("Immune B", "#83729C"),
    ("Immune NK", "#3D687A"),
    ("Immune mast", "#C29B59"),
]

MODULE_LABELS = {
    "H1_IFNG_Response": "IFN-γ response",
    "H1_TypeI_IFN_ISG": "Type I IFN / ISG",
    "H1_MHCI_Core": "MHC-I core",
    "H1_MHCI_APM_Proteasome": "MHC-I APM",
    "H1_Immunoproteasome_Split": "Immunoproteasome",
    "H1_MHCII_APM": "MHC-II APM",
    "Immune_Checkpoint_Signature": "Immune checkpoint-related signature",
    "H1_CXCL9_10_11": "CXCL9/10/11–CXCR3",
    "T_Cytotoxicity_TNK": "T/NK cytotoxicity",
    "T_Abundance": "T cell abundance",
    "T_Activation_Costim": "T activation & costimulation",
    "T_Exhaustion_Dysfunction": "T exhaustion / dysfunction",
    "H2_IGHG1": "IGHG1",
    "H2_IGHA1_2": "IGHA1 / IGHA2",
    "H2_Activating_FcgR": "Activating FcγR",
    "H2_Complement_C1Q": "Complement C1q / C3",
    "H3_HEV_Signature": "High endothelial venule (HEV)",
    "H3_mRegDC_Mature": "Mature mregDC",
    "H3_Lymphoid_Organogenesis": "Lymphoid organogenesis / TLS",
    "H3_Pan_Endothelial": "Pan-endothelial",
    "Mye_Repair_Resolving": "Repair / resolving myeloid",
    "Mye_Phagocytosis": "Myeloid phagocytosis",
    "Mye_ProInflam_Chemokine": "Pro-inflammatory myeloid",
    "Mye_SPP1_TREM2_Suppressive": "SPP1 / TREM2 myeloid",
    "H4_myCAF_FAP": "FAP+ myCAF",
    "H4_ECM_Collagen": "ECM & collagen",
    "H5_Wound_Healing_Repair": "Wound healing & repair",
    "H5_Angiogenesis": "Angiogenesis",
    "H7_WNT_BetaCatenin": "WNT / β-catenin",
    "CRC_Epithelial_Identity": "CRC epithelial identity",
}

CMAP_Z = LinearSegmentedColormap.from_list(
    "diverging_z",
    ["#2B4C7E", "#6991B8", "#DCE6F0", "#F9FAFB", "#F5E1D3", "#D4846A", "#963A34"],
    N=256,
)
CMAP_EXPR = LinearSegmentedColormap.from_list(
    "sequential_expr",
    ["#F5F4F1", "#E7DDD0", "#D7BA9E", "#C58F79", "#A86464", "#783E50"],
    N=256,
)
CMAP_AUC = LinearSegmentedColormap.from_list(
    "diverging_auc",
    ["#255459", "#528E91", "#B8D8D8", "#FFFFFF", "#F3D5D8", "#C86D77", "#842E3B"],
    N=256,
)
CMAP_SPATIAL = LinearSegmentedColormap.from_list(
    "spatial_score",
    ["#E5E8EC", "#BDD3E2", "#6FA3BD", "#E8C87D", "#D6855A", "#A8423B", "#5C1A1B"],
    N=256,
)


def apply_rcparams(edge_color: str = "#334155", lw: float = 0.55) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Inter", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": lw,
        "axes.edgecolor": edge_color,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#1E293B",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


class FigureCanvas:
    """Millimeter-indexed matplotlib figure layout wrapper."""

    def __init__(self, width_mm: float, height_mm: float, ox_mm: float = 0.0, oy_mm: float = 0.0):
        self.w = width_mm
        self.h = height_mm
        self.ox = ox_mm
        self.oy = oy_mm
        self.fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), facecolor="#FFFFFF")

    def add_axes_mm(self, x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, **kwargs):
        lx = (x_mm - self.ox) / self.w
        ly = (self.h - (y_top_mm - self.oy) - h_mm) / self.h
        return self.fig.add_axes([lx, ly, w_mm / self.w, h_mm / self.h], **kwargs)

    def text_mm(self, x_mm: float, y_top_mm: float, text: str, **kwargs):
        tx = (x_mm - self.ox) / self.w
        ty = (self.h - (y_top_mm - self.oy)) / self.h
        return self.fig.text(tx, ty, text, **kwargs)


def open_spines(ax, lw: float = 0.55, color: str = "#1E2933") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.spines["left"].set_edgecolor(color)
    ax.spines["bottom"].set_edgecolor(color)


def save_figure(fig, out_dir: Path, stem: str, formats=("pdf", "svg", "png"), dpi: int = DEFAULT_DPI) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out_dir / f"{stem}.{ext}", format=ext, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
