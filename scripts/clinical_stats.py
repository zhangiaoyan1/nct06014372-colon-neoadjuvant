#!/usr/bin/env python3
"""Primary and secondary clinical endpoint statistics for NCT06014372."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def simon_twostage_pvalue(obs_responses: int, p0: float, n1: int = 14, r1: int = 0, n2: int = 25) -> float:
    """One-sided stopping-rule tail probability P(continue at stage 1 and X1 + X2 >= obs | p0)."""
    tail_p = 0.0
    for x1 in range(r1 + 1, n1 + 1):
        p_x1 = float(stats.binom.pmf(x1, n1, p0))
        rem = max(0, obs_responses - x1)
        p_x2 = float(stats.binom.sf(rem - 1, n2, p0)) if rem > 0 else 1.0
        tail_p += p_x1 * p_x2
    return tail_p


def compute_clinical_summary(data_dir: Path) -> pd.DataFrame:
    rates = pd.read_csv(data_dir / "clinical/efficacy_rates.csv")
    consort = pd.read_csv(data_dir / "clinical/consort_counts.csv")
    ck = {(str(r["step"]).strip(), str(r["cohort"]).strip()): int(r["n"]) for _, r in consort.iterrows()}

    rows = []
    for _, r in rates.iterrows():
        k, n = int(r["numerator"]), int(r["denominator"])
        lo, hi = clopper_pearson_ci(k, n)
        pval = None
        method = "Two-sided Clopper-Pearson exact 95% CI"
        if r["cohort"] == "A" and r["endpoint"] == "pCR":
            pval = float(stats.binomtest(k, n, p=0.30, alternative="greater").pvalue)
            method += "; one-sided exact binomial test vs p0=0.30"
        rows.append({
            "cohort": f"Cohort {r['cohort']} (mITT)",
            "endpoint": r["endpoint"],
            "responders": k,
            "evaluables": n,
            "rate_pct": round(100.0 * k / n, 2),
            "ci95_low_pct": round(100.0 * lo, 2),
            "ci95_high_pct": round(100.0 * hi, 2),
            "p_value": round(pval, 6) if pval is not None else "",
            "method": method,
        })

    # Surgical population pCR in Cohort A (excluding 1 nonoperative watch-and-wait cCR)
    n_a_surg = ck[("Underwent surgery", "A")]
    k_a_pcr = int(rates[(rates["cohort"] == "A") & (rates["endpoint"] == "pCR")]["numerator"].iloc[0])
    lo_as, hi_as = clopper_pearson_ci(k_a_pcr, n_a_surg)
    rows.append({
        "cohort": "Cohort A (surgical)",
        "endpoint": "pCR",
        "responders": k_a_pcr,
        "evaluables": n_a_surg,
        "rate_pct": round(100.0 * k_a_pcr / n_a_surg, 2),
        "ci95_low_pct": round(100.0 * lo_as, 2),
        "ci95_high_pct": round(100.0 * hi_as, 2),
        "p_value": "",
        "method": "Two-sided Clopper-Pearson exact 95% CI",
    })

    # All-enrolled sensitivity in Cohort B (including 2 pre-treatment withdrawals)
    n_b_enr = ck[("mITT cohort", "B")] + ck[("Withdrawn", "B")]
    k_b_pcr = int(rates[(rates["cohort"] == "B") & (rates["endpoint"] == "pCR")]["numerator"].iloc[0])
    lo_be, hi_be = clopper_pearson_ci(k_b_pcr, n_b_enr)
    rows.append({
        "cohort": "Cohort B (all enrolled)",
        "endpoint": "pCR",
        "responders": k_b_pcr,
        "evaluables": n_b_enr,
        "rate_pct": round(100.0 * k_b_pcr / n_b_enr, 2),
        "ci95_low_pct": round(100.0 * lo_be, 2),
        "ci95_high_pct": round(100.0 * hi_be, 2),
        "p_value": "",
        "method": "All-enrolled sensitivity analysis (pre-treatment withdrawals counted as non-pCR)",
    })

    # Simon two-stage minimax hypothesis test in Cohort B (first 39 evaluable patients: 7 pCR; stage 1: 1/14)
    p_simon = simon_twostage_pvalue(obs_responses=7, p0=0.035, n1=14, r1=0, n2=25)
    lo_s, hi_s = clopper_pearson_ci(7, 39)
    rows.append({
        "cohort": "Cohort B (Simon two-stage n=39)",
        "endpoint": "pCR (hypothesis test)",
        "responders": 7,
        "evaluables": 39,
        "rate_pct": round(100.0 * 7 / 39, 2),
        "ci95_low_pct": round(100.0 * lo_s, 2),
        "ci95_high_pct": round(100.0 * hi_s, 2),
        "p_value": round(p_simon, 6),
        "method": "Simon two-stage minimax (p0=0.035, p1=0.15, n1=14, r1=0, n=39, r=3)",
    })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute clinical endpoint confidence intervals and hypothesis tests.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = compute_clinical_summary(args.data_dir)
    out_path = args.out_dir / "clinical_endpoint_summary.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    print(f"[clinical_stats] saved {out_path}")


if __name__ == "__main__":
    main()
