#!/usr/bin/env python3
"""Reference algorithms for spatial coordinate registration, cell annotation,
stromal composition standardization, and weighted preranked GSEA on raw H5AD data.

Note: Raw spatial sequencing and H&E-segmented H5AD count matrices are hosted
under controlled access at GSA-Human (see README.md). Once downloaded into a
local directory containing Pt1.h5ad..Pt4.h5ad, 50-um bin annotations, and the
GSE178341 reference profile matrix, these functions execute the upstream steps
used to produce the processed tables in data/spatial/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

# Physical H&E crop origins (microns) corresponding to 1.25 um/px registration frames
SLIDE_ORIGINS_UM = {
    "Pt1": (300.0, 1200.0),
    "Pt2": (1225.0, 800.0),
    "Pt3": (887.5, 850.0),
    "Pt4": (1075.0, 62.5),
}

MARKER_PANELS = {
    "Epi": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT20", "CDH17", "VIL1", "CEACAM5", "ELF3", "CLDN4"],
    "MalWNT": ["LGR5", "ASCL2", "OLFM4", "SOX9", "RNF43", "AXIN2", "MYC", "CEACAM6", "TGFBI", "LCN2", "EPHB2", "SMOC2"],
    "NormDiff": ["CA1", "CA2", "SLC26A3", "AQP8", "GUCA2A", "GUCA2B", "MUC2", "CLCA1", "SPINK4", "CA4", "FABP1", "PIGR"],
    "T": ["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "TRBC1", "TRBC2", "CD247", "CD8A"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "PRF1", "GZMB"],
    "B": ["MS4A1", "CD79A", "CD79B", "CD19", "CD22", "FCRL5", "PAX5", "CR2"],
    "PlasmaNonIG": ["MZB1", "TNFRSF17", "DERL3", "PRDM1", "FKBP11", "TXNDC5", "POU2AF1"],
    "Mye": ["CD68", "CD14", "LYZ", "CSF1R", "C1QA", "C1QB", "C1QC", "AIF1", "TYROBP", "FCER1G", "CD163", "MS4A7"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"],
    "Fibro": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "COL6A3", "SFRP2"],
    "SMC": ["MYH11", "ACTG2", "DES", "CNN1", "SYNPO2", "ACTA2"],
    "EndoNonEMCN": ["PECAM1", "VWF", "CLDN5", "PLVAP", "CDH5", "ERG"],
}

# Cohort-mean UMI proportions across Fibroblast, Smooth muscle / mural, and Endothelial in L_B
STROMAL_WEIGHTS_W1 = np.array([0.53272239, 0.39014955, 0.07712806], dtype=np.float64)
STROMAL_WEIGHTS_W2 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)


def optimize_rigid_translation(
    x_base_um: np.ndarray,
    y_base_um: np.ndarray,
    cell_umi: np.ndarray,
    bins_50um: pd.DataFrame,
    search_um: float = 50.0,
    step_um: float = 12.5,
    match_radius_um: float = 36.0,
) -> tuple[float, float, float]:
    """2D translation grid search maximizing 50-um UMI correlation + spatial match fraction."""
    tree = cKDTree(bins_50um[["x", "y"]].values)
    bin_umi = pd.to_numeric(bins_50um["total_UMI"], errors="coerce").fillna(0.0).values
    best_obj = -1e9
    best_shift = (0.0, 0.0, 0.0)

    grid = np.arange(-search_um, search_um + 0.1, step_um)
    for dx in grid:
        for dy in grid:
            dist, idx = tree.query(np.column_stack([x_base_um + dx, y_base_um + dy]), k=1)
            matched = dist <= match_radius_um
            agg = np.bincount(idx[matched], weights=cell_umi[matched], minlength=len(bins_50um))
            r_val = float(np.corrcoef(bin_umi, agg)[0, 1]) if agg.std() > 0 else 0.0
            obj = r_val + 0.15 * float(matched.mean())
            if obj > best_obj:
                best_obj = obj
                best_shift = (float(dx), float(dy), r_val)
    return best_shift


def calibrate_multinomial_profiles(
    x_counts: sp.csr_matrix,
    mu_ref: np.ndarray,
    w_50um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Platform capture-ratio calibration of scRNA-seq reference profiles against slice bulk."""
    inf_umi = np.asarray(x_counts.sum(axis=1)).ravel()
    exp_bulk = mu_ref @ w_50um
    obs_bulk = (np.asarray(x_counts.sum(axis=0)).ravel() + 1.0) / (float(inf_umi.sum()) + mu_ref.shape[0])
    gamma = np.clip(obs_bulk / np.maximum(exp_bulk, 1e-9), 0.1, 10.0)
    mu_cal = mu_ref * gamma[:, None]
    mu_cal /= mu_cal.sum(axis=0, keepdims=True)

    log_lik = x_counts @ np.log(np.maximum(mu_cal, 1e-12))
    post = np.exp(log_lik - log_lik.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    return mu_cal, post


def signed_tumor_boundary_distance(bins_50um: pd.DataFrame, half_bin_um: float = 25.0) -> np.ndarray:
    """Signed distance (um) to nearest 50-um Malignant_Epithelial boundary (<0 exterior, >0 interior)."""
    coords = bins_50um[["x", "y"]].values
    is_mal = (bins_50um["compartment"].values == "Malignant_Epithelial")
    if is_mal.sum() == 0 or (~is_mal).sum() == 0:
        return np.full(len(bins_50um), np.nan)

    mal_tree = cKDTree(coords[is_mal])
    nonmal_tree = cKDTree(coords[~is_mal])
    signed_d = np.empty(len(bins_50um), dtype=np.float64)

    d_int, _ = nonmal_tree.query(coords[is_mal], k=1)
    signed_d[is_mal] = np.maximum(d_int - half_bin_um, 1.0)

    d_ext, _ = mal_tree.query(coords[~is_mal], k=1)
    signed_d[~is_mal] = -np.maximum(d_ext - half_bin_um, 1.0)
    return signed_d


def standardize_stromal_cpm(
    cpm_by_lineage: dict[str, pd.DataFrame],
    weights: np.ndarray = STROMAL_WEIGHTS_W1,
    lineages: tuple[str, str, str] = ("Fibroblast", "Smooth_Muscle_Mural", "Endothelial"),
) -> pd.DataFrame:
    """Combine lineage-specific CPM profiles under fixed weights prior to log2(CPM + 1)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    combined_cpm = sum(w[i] * cpm_by_lineage[lin] for i, lin in enumerate(lineages))
    return np.log2(combined_cpm + 1.0)


def preranked_gsea(
    gene_ranks: pd.Series,
    pathways: dict[str, list[str]],
    min_size: int = 15,
    max_size: int = 500,
    n_perm: int = 1000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Weighted (p=1) Subramanian preranked GSEA with gene-set-size-matched null permutations."""
    s = gene_ranks.dropna().sort_values(ascending=False)
    genes = s.index.to_numpy()
    scores = s.to_numpy(dtype=np.float64)
    abs_r = np.abs(scores)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    n_tot = len(genes)

    filtered = {}
    for pname, glist in pathways.items():
        hits = np.array(sorted({gene_to_idx[g] for g in glist if g in gene_to_idx}), dtype=np.int32)
        if min_size <= len(hits) <= max_size:
            filtered[pname] = hits

    rng = np.random.default_rng(seed)
    null_cache: dict[int, np.ndarray] = {}
    unique_sizes = sorted({len(h) for h in filtered.values()})
    for k in unique_sizes:
        null_es = np.empty(n_perm, dtype=np.float64)
        miss_step = 1.0 / (n_tot - k)
        for p_i in range(n_perm):
            h = np.sort(rng.choice(n_tot, size=k, replace=False))
            w = abs_r[h]
            w_sum = w.sum()
            hit_w = w / w_sum if w_sum > 0 else np.full(k, 1.0 / k)
            gaps = np.diff(np.concatenate([[-1], h, [n_tot - 1]])) - 1
            # Running enrichment extremes occur directly before or at each hit index
            cum_misses = np.cumsum(gaps[:-1]) * miss_step
            cum_hits = np.cumsum(hit_w)
            top_peaks = cum_hits - cum_misses
            bot_troughs = (cum_hits - hit_w) - cum_misses
            mx = float(top_peaks.max())
            mn = float(bot_troughs.min())
            null_es[p_i] = mx if abs(mx) >= abs(mn) else mn
        null_cache[k] = null_es

    rows = []
    for pname, hits in filtered.items():
        k = len(hits)
        miss_step = 1.0 / (n_tot - k)
        w = abs_r[hits]
        hit_w = w / w.sum() if w.sum() > 0 else np.full(k, 1.0 / k)
        gaps = np.diff(np.concatenate([[-1], hits, [n_tot - 1]])) - 1
        cum_misses = np.cumsum(gaps[:-1]) * miss_step
        cum_hits = np.cumsum(hit_w)
        top_peaks = cum_hits - cum_misses
        bot_troughs = (cum_hits - hit_w) - cum_misses
        mx, mn = float(top_peaks.max()), float(bot_troughs.min())
        es = mx if abs(mx) >= abs(mn) else mn

        null_es = null_cache[k]
        if es >= 0:
            same_sign = null_es[null_es >= 0]
            mean_null = float(same_sign.mean()) if len(same_sign) > 0 else 1.0
            nes = es / max(mean_null, 1e-9)
            pval = float(((same_sign >= es).sum() + 1) / (len(same_sign) + 1))
        else:
            same_sign = null_es[null_es < 0]
            mean_null = float(np.abs(same_sign).mean()) if len(same_sign) > 0 else 1.0
            nes = es / max(mean_null, 1e-9)
            pval = float(((same_sign <= es).sum() + 1) / (len(same_sign) + 1))

        rows.append({
            "pathway_name": pname,
            "n_detected": k,
            "ES": es,
            "NES": nes,
            "nominal_p": pval,
        })
    return pd.DataFrame(rows)
