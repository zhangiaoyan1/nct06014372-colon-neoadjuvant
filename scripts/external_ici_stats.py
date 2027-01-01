#!/usr/bin/env python3
"""External pretreatment CRC immunotherapy cohort AUROC and Van Elteren analyses."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm

ROOT = Path(__file__).resolve().parents[1]

FIG4G_10_MODULES = [
    "Immune_Checkpoint_Signature",
    "H1_TypeI_IFN_ISG",
    "H1_CXCL9_10_11",
    "H1_Immunoproteasome_Split",
    "H1_MHCI_APM_Proteasome",
    "H1_MHCI_Core",
    "H1_IFNG_Response",
    "T_Cytotoxicity_TNK",
    "H1_MHCII_APM",
    "H3_Lymphoid_Organogenesis",
]

FIGS2D_30_MODULES = [
    "Immune_Checkpoint_Signature",
    "H1_IFNG_Response",
    "H1_TypeI_IFN_ISG",
    "H1_MHCI_Core",
    "H1_MHCI_APM_Proteasome",
    "H1_Immunoproteasome_Split",
    "H1_MHCII_APM",
    "H1_CXCL9_10_11",
    "T_Cytotoxicity_TNK",
    "T_Abundance",
    "T_Activation_Costim",
    "T_Exhaustion_Dysfunction",
    "H2_IGHG1",
    "H2_IGHA1_2",
    "H2_Activating_FcgR",
    "H2_Complement_C1Q",
    "Mye_Phagocytosis",
    "Mye_ProInflam_Chemokine",
    "Mye_SPP1_TREM2_Suppressive",
    "Mye_Repair_Resolving",
    "H3_Lymphoid_Organogenesis",
    "H3_mRegDC_Mature",
    "H3_HEV_Signature",
    "H3_Pan_Endothelial",
    "H5_Angiogenesis",
    "H4_myCAF_FAP",
    "H4_ECM_Collagen",
    "H5_Wound_Healing_Repair",
    "H7_WNT_BetaCatenin",
    "CRC_Epithelial_Identity",
]

DISPLAY_COLUMNS = [
    ("pMMR_pooled", "pMMR", None),
    ("dMMR_pooled", "dMMR", None),
    ("GSE235919", "pMMR", "GSE235919"),
    ("GSE289583", "pMMR", "GSE289583"),
    ("GSE236581_pMMR", "pMMR", "GSE236581_pMMR"),
    ("GSE179351", "pMMR", "GSE179351"),
    ("GSE236581_dMMR", "dMMR", "GSE236581_dMMR"),
]


def stratified_concordance(cohort_groups: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, int, int, int]:
    """Stratified within-cohort concordant-pair AUROC and tie-corrected two-sided Van Elteren P."""
    u_sum, pair_sum, var_sum = 0.0, 0, 0.0
    n_pos_tot, n_neg_tot = 0, 0
    for _, (scores, labels) in cohort_groups.items():
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        n1, n0 = len(pos), len(neg)
        if n1 == 0 or n0 == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        u_k = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
        n_k = n1 + n0
        _, counts = np.unique(scores, return_counts=True)
        tie_corr = float(np.sum(counts**3 - counts)) / (n_k * (n_k - 1)) if n_k > 1 else 0.0
        var_k = (n1 * n0 / 12.0) * ((n_k + 1.0) - tie_corr)
        u_sum += u_k
        pair_sum += n1 * n0
        var_sum += var_k
        n_pos_tot += n1
        n_neg_tot += n0

    if pair_sum == 0:
        return np.nan, np.nan, n_pos_tot, n_neg_tot, 0
    auc = u_sum / pair_sum
    if n_pos_tot < 2 or n_neg_tot < 2 or var_sum <= 0:
        return auc, np.nan, n_pos_tot, n_neg_tot, pair_sum
    z_stat = (u_sum - 0.5 * pair_sum) / np.sqrt(var_sum)
    pval = float(2.0 * norm.sf(abs(z_stat)))
    return auc, pval, n_pos_tot, n_neg_tot, pair_sum


def single_cohort_auroc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, int, int, int]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan, n1, n0, 0
    diff = pos[:, None] - neg[None, :]
    auc = float((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (n1 * n0)
    if n1 < 2 or n0 < 2:
        return auc, np.nan, n1, n0, n1 * n0
    pval = float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
    return auc, pval, n1, n0, n1 * n0


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    adj = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    q[valid] = out
    return q


def compute_external_auroc(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores_df = pd.read_csv(data_dir / "external/ici_patient_scores.tsv.gz", sep="\t")
    sigs_df = pd.read_csv(data_dir / "signatures/functional_gene_sets.tsv", sep="\t")
    all_modules = sigs_df["module_id"].tolist()
    label_map = dict(zip(sigs_df["module_id"], sigs_df["display_label"]))

    long_rows = []
    auc_wide = pd.DataFrame({"module_id": all_modules, "display_label": [label_map[m] for m in all_modules]}).set_index("module_id")
    p_wide = auc_wide.copy()
    q_wide = auc_wide.copy()

    for col_name, mmr_grp, single_coh in DISPLAY_COLUMNS:
        mods_present = sorted(scores_df[scores_df["mmr_group"] == mmr_grp]["module_id"].unique())
        col_records = []
        for mod in all_modules:
            if mod not in mods_present:
                col_records.append((mod, np.nan, np.nan, 0, 0, 0))
                continue
            if single_coh is None:
                sub = scores_df[(scores_df["mmr_group"] == mmr_grp) & (scores_df["module_id"] == mod)]
                cdict = {c: (g["score"].values, g["response"].values) for c, g in sub.groupby("cohort")}
                auc, pv, n1, n0, npairs = stratified_concordance(cdict)
            else:
                sub = scores_df[(scores_df["cohort"] == single_coh) & (scores_df["module_id"] == mod)]
                auc, pv, n1, n0, npairs = single_cohort_auroc(sub["score"].values, sub["response"].values)
            col_records.append((mod, auc, pv, n1, n0, npairs))

        qvals = benjamini_hochberg(np.array([r[2] for r in col_records], dtype=float))
        m_family = int(np.isfinite([r[2] for r in col_records]).sum())

        for (mod, auc, pv, n1, n0, npairs), qv in zip(col_records, qvals):
            auc_wide.loc[mod, col_name] = auc
            p_wide.loc[mod, col_name] = pv
            q_wide.loc[mod, col_name] = qv
            long_rows.append({
                "column": col_name,
                "mmr_group": mmr_grp,
                "module_id": mod,
                "display_label": label_map[mod],
                "n_responders": n1,
                "n_nonresponders": n0,
                "n_pairs": npairs,
                "auroc": auc,
                "nominal_p": pv,
                "bh_family_size": m_family if np.isfinite(pv) else 0,
                "bh_fdr_q": qv,
            })

    return pd.DataFrame(long_rows), auc_wide.reset_index(), p_wide.reset_index(), q_wide.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute external pretreatment CRC ICI AUROC matrices.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    long_df, auc_w, p_w, q_w = compute_external_auroc(args.data_dir)
    long_df.to_csv(args.out_dir / "external_ici_auroc_all57.tsv", sep="\t", index=False)

    for tag, subset in [("fig4g_10programs", FIG4G_10_MODULES), ("figs2d_30programs", FIGS2D_30_MODULES)]:
        auc_w.set_index("module_id").loc[subset].reset_index().to_csv(
            args.out_dir / f"{tag}_auroc.tsv", sep="\t", index=False
        )
        p_w.set_index("module_id").loc[subset].reset_index().to_csv(
            args.out_dir / f"{tag}_nominal_p.tsv", sep="\t", index=False
        )
        q_w.set_index("module_id").loc[subset].reset_index().to_csv(
            args.out_dir / f"{tag}_bh_fdr_q.tsv", sep="\t", index=False
        )

    print(f"[external_ici_stats] wrote {args.out_dir / 'external_ici_auroc_all57.tsv'}")


if __name__ == "__main__":
    main()
