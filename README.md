# flood-dem-lab

Public-safe engineering workspace isolated from active thesis/proposal drafts. Packages verified **v29** experiment results comparing global Digital Elevation Models (**SRTM**, **Copernicus DEM GLO-30**, and **ALOS AW3D30**) for ML-based flood susceptibility mapping along the **Semarang–Demak coastal area, Central Java**.

> **Source boundary:** Only derived CSV/JSON outputs and PNG figures are copied here (read-only) from the local research workspace. No proposal drafts, internal audit notes, raw credentials, or Google Earth Engine service accounts belong in this repository.

## Headline Findings (Canonical `v29` Config)

- **Canonical RF config:** `n_estimators=200, max_depth=12, min_samples_leaf=2, max_features='sqrt', class_weight='balanced'` (`data/v29/CANON_PARAMS.json`).
- **DEM choice dominates model tweaking (~5–10×):** Across **8 of 8 model families** (`ExtraTrees`, `XGBoost`, `LightGBM`, `Random Forest`, `HistGradientBoosting`, `Logistic Regression`, `MLP`), the spatial-CV ranking is identical: **`GLO-30 > AW3D30 > SRTM`** (`p < 0.001`, paired 16-block spatial bootstrap).
- **Tree-ensemble swapping is flat on GLO-30:** `|ΔAUC| ≤ 0.0035` vs. baseline RF (`p ∈ [0.278, 0.566]`, not statistically significant).
- **Buffered spatial CV (0 → 2,000 m):** With 22.6% of training points removed at `2,000 m` buffer, the `GLO-30 − SRTM` gap widens from `+0.0190` to **`+0.0254`**.
- **Feature ablation:** Non-DEM baseline (19 features) reaches `0.8709`; adding SRTM gives `0.8706`, AW3D30 `0.8746`, and GLO-30 **`0.8895`** (`+0.0186`, F1 `+0.0424`).

## Workspace Structure

```text
flood-dem-lab/
├── data/v29/          # Canonical params, SHA-256 manifest, and 12 verified result CSV/JSON files
├── assets/figures/    # Publication-ready PNG charts and coastal susceptibility maps
├── docs/SPEC.md       # Architecture plan for the web explorer and Python benchmark library
├── src/flood_dem_lab/ # Reusable manifest, quantile/buffered spatial CV, bootstrap & calibration package
├── tests/             # 20 pytest checks covering unit logic, SHA-256 integrity & v29 regression guards
├── .github/workflows/ # GitHub Actions CI running pytest on push/PR
└── web/               # Interactive research explorer (Milestone 2, target: flood.nxtirfan.tech)
```

## Quick Start (Python)

```bash
pip install -e ".[dev]"
pytest -v
```

## Related Baseline

Builds on the published SMDS study: [DOI 10.15294/smds.v1i1.62500](https://journal.unnes.ac.id/journals/smds/article/view/62500).
