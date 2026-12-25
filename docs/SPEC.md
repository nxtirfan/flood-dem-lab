# Architecture Spec — `flood-dem-lab`

## Goal
Turn verified **v29** spatial flood-susceptibility experiments into two compounding, public-safe assets without touching active thesis files in `D:\Kuliah\1_Metopen\`:

1. **Interactive Web Explorer (`web/` → `flood.nxtirfan.tech`)** — visual companion for advisor reviews, journal reviewers, and ML recruiters.
2. **Reproducible Spatial-CV Benchmark Package (`src/` + `tests/`)** — reusable Python toolkit for spatial block CV, buffered CV, paired block bootstrap, and SHA-256 artifact manifests.

## Non-Negotiable Isolation Rules
- Never place `.credentials/`, GEE keys, `.tex`/`.pdf` thesis drafts, `chatgpt.md`, or Google Drive sync artifacts inside this workspace.
- Every number rendered in `web/` or asserted in `tests/` must read directly from `data/v29/results/*.csv` and `data/v29/CANON_PARAMS.json` (zero hardcoded duplicate metrics).

## Milestone 1 — Data Integrity & Core Benchmark Package (`src/` + `tests/`)
- `src/flood_dem_lab/manifest.py`: verify SHA-256 hashes of `data/v29/results/*` and `CANON_PARAMS.json`.
- `src/flood_dem_lab/spatial_cv.py`: quantile grid block splitter (`3×3` through `6×6`) + distance-based buffered spatial CV mask.
- `src/flood_dem_lab/bootstrap.py`: paired spatial block bootstrap (`ΔAUC`, 95% CI, two-sided p-value).
- `tests/`: unit tests proving zero spatial leakage inside buffered splits, deterministic seeding, and exact consistency of shipped `v29` CSV outputs.
- GitHub Actions workflow running `pytest` on every push.

## Milestone 2 — Interactive Web Explorer (`web/`)
- Lightweight static Astro + Tailwind CSS v4 app matching `nxtirfan.tech` design language (calm light default + optional dark mode, Niigo plum accent, zero neon clutter).
- Views reading directly from `data/v29/results/`:
  1. **Overview** — headline thesis (`DEM choice dominates model choice`), key metrics, coastal study-area map.
  2. **8-Model Benchmark (`exp2`)** — interactive chart & table comparing `GLO-30`, `AW3D30`, and `SRTM` with 95% CI error bars.
  3. **RF Tuning Sweep (`exp1`)** — filterable view of 78 configurations (`max_features='sqrt'` vs `0.3` vs `0.5`, `n_estimators` convergence).
  4. **Ablation & Spatial Robustness (`exp3`, `exp4a`, `exp4b`)** — non-DEM vs DEM-only vs Full-24 and buffered spatial CV (`0 → 2,000 m`).
  5. **Maps Gallery** — `fig_prob_maps_id.png`, `fig_spatial_sensitivity.png`, `fig_agreement.png`, `fig_dem_characteristics.png`.
- Deploy to GitHub Pages (subdomain `flood.nxtirfan.tech` via 1 `CNAME` record in `namify.get.tech`!).
