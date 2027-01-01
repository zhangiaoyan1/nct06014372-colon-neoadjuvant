#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

python3 scripts/clinical_stats.py
python3 scripts/external_ici_stats.py
python3 scripts/fig1_consort.py
python3 scripts/fig2_efficacy.py
python3 scripts/fig3_swimmer.py
python3 scripts/fig4_spatial.py
python3 scripts/supp_figs.py
