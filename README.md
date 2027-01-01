# Neoadjuvant Envafolimab Alone or With CAPEOX for Locally Advanced Colon Cancer: A Dual-Cohort Phase II Trial Stratified by Mismatch Repair Status (NCT06014372)

Statistical analysis, spatial transcriptomic processing, and figure-generation code accompanying the dual-cohort phase II clinical trial of mismatch repair-stratified neoadjuvant envafolimab monotherapy (Cohort A, dMMR, `n = 25`) or envafolimab plus CAPEOX (Cohort B, pMMR, `n = 42`) in locally advanced colon cancer (ClinicalTrials.gov: `NCT06014372`).

## Repository Structure

- `run_all.sh`: End-to-end execution script reproducing statistical summary tables and publication figures once input datasets are placed under `data/`.
- `requirements.txt`: Python package dependencies.
- `scripts/`
  - `clinical_stats.py`: Exact two-sided Clopper-Pearson 95% confidence intervals, Cohort A one-sided exact binomial test (`alpha = 0.05` vs `p0 = 0.30`), and Cohort B Simon two-stage minimax stopping-rule p-value (`p0 = 0.035`, `p1 = 0.15`, `n1 = 14`, `n = 39`).
  - `external_ici_stats.py`: Single-cohort two-sided Mann-Whitney U AUROC, stratified within-cohort concordant-pair pooled AUROC, tie-corrected two-sided Van Elteren p-values, and Benjamini-Hochberg FDR adjustment across external pre-treatment colorectal cancer immunotherapy cohorts (`N = 81`).
  - `spatial_processing.py`: Core routines for 2D rigid H&E-to-50-um coordinate registration, platform-calibrated multinomial single-cell classification, fixed-weight stromal composition standardization, tumor-boundary distance calculation, and weighted pre-ranked GSEA (`seed = 2026`).
  - `fig1_consort.py`: Generates Figure 1 (CONSORT trial profile and patient disposition diagram).
  - `fig2_efficacy.py`: Generates Figure 2 (clinical and pathological response rates, TRG/Cycle 2 distributions, and `cT -> ypT` / `cN -> ypN` stage transitions).
  - `fig3_swimmer.py`: Generates Figure 3 (individual treatment and surgical timelines).
  - `fig4_spatial.py`: Generates Figure 4 (`Figure4.pdf`, `Figure4.svg`, `Figure4.png`) and standalone editable subpanels (`Figure4_A.svg` to `Figure4_G.svg`).
  - `supp_figs.py`: Generates Supplementary Figures S1 and S2.
  - `plot_utils.py`: Shared matplotlib typography and color palette configuration (`svg.fonttype = 'none'`, `pdf.fonttype = 42`).

## Requirements

Python 3.10+ with standard scientific computing libraries (`numpy`, `scipy`, `pandas`, `matplotlib`, `Pillow`):

```bash
pip install -r requirements.txt
```

## Data Availability and Directory Layout

Spatial transcriptomic data and processed matrices from this study are archived at the China National Center for Bioinformation / National Genomics Data Center (CNCB-NGDC; Genome Sequence Archive for Human [GSA-Human] / OMIX, see manuscript *Data and Code Availability* statement for accession numbers). Public colorectal cancer scRNA-seq reference (`GSE178341`) and pre-treatment immunotherapy transcriptomic datasets (`GSE235919`, `GSE289583`, `GSE236581`, `GSE179351`, `GSE205506`) are available from NCBI GEO, and curated signature definitions are provided in *Supplementary Data 1* and *Source Data*.

To reproduce all tables and figures locally, place the downloaded input tables under `data/` (`data/clinical/`, `data/signatures/`, `data/external/`, and `data/spatial/`) and run:

```bash
bash run_all.sh
```

Outputs are written to `results/tables/` and `results/figures/`.

## License

Released under the MIT License (see `LICENSE`).
