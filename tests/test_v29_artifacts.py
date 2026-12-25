import json
from pathlib import Path

import pandas as pd

V29 = Path(__file__).resolve().parents[1] / "data" / "v29"
RES = V29 / "results"


def test_canon_params_match_top_ranked_rf_config():
    canon = json.loads((V29 / "CANON_PARAMS.json").read_text(encoding="utf-8"))
    ranked = pd.read_csv(RES / "exp1_rf_tuning_ranked.csv")
    assert len(ranked) == 78
    top = ranked.iloc[0]
    assert int(top["config_id"]) == 15
    assert int(top["n_estimators"]) == canon["n_estimators"]
    assert int(top["max_depth"]) == canon["max_depth"]
    assert int(top["min_samples_leaf"]) == canon["min_samples_leaf"]
    assert top["max_features"] == canon["max_features"]
    assert top["class_weight"] == canon["class_weight"]


def test_all_eight_models_rank_glo30_gt_aw3d30_gt_srtm():
    df = pd.read_csv(RES / "exp2_model_comparison.csv")
    piv = df.pivot(index="model", columns="dem", values="auc_cv_mean")
    assert len(piv) == 8
    for model, row in piv.iterrows():
        assert row["glo30"] > row["aw3d30"] > row["srtm"], f"Unexpected ranking for {model}: {row}"


def test_dem_bootstrap_glo30_over_srtm_significant_for_all_models():
    df = pd.read_csv(RES / "exp2_model_dem_block_bootstrap.csv")
    sub = df[df["pair"] == "glo30_minus_srtm"]
    assert len(sub) == 8
    assert (sub["ci_low"] > 0.0).all()
    assert sub["significant_95"].all()


def test_tree_ensembles_not_significantly_different_from_rf_baseline_on_glo30():
    df = pd.read_csv(RES / "exp2_model_vs_rf_bootstrap.csv")
    tree_models = {"RF_SpatialCV_Tuned", "ExtraTrees", "XGBoost", "LightGBM", "HistGradientBoosting"}
    sub = df[(df["dem"] == "glo30") & (df["model_vs_rf_base"].isin(tree_models))]
    assert len(sub) == len(tree_models)
    assert (sub["delta_obs"].abs() <= 0.004).all()
    assert (~sub["significant_95"]).all()


def test_cross_track_guard_exp2_matches_exp3_full_24():
    exp2 = pd.read_csv(RES / "exp2_model_comparison.csv")
    exp3 = pd.read_csv(RES / "exp3_feature_ablation.csv")
    r2 = exp2[exp2["model"] == "RF_SpatialCV_Tuned"].set_index("dem")["auc_cv_mean"]
    r3 = exp3[exp3["n_features"] == 24].set_index("dem")["auc_cv_mean"]
    for dem in ("srtm", "glo30", "aw3d30"):
        assert abs(float(r2[dem]) - float(r3[dem])) < 1e-10


def test_buffered_spatial_cv_gap_widens_at_2000m():
    df = pd.read_csv(RES / "exp4b_buffered_spatial_cv.csv")
    piv = df.pivot(index="buffer_m", columns="dem", values="auc_cv_mean")
    for _, row in piv.iterrows():
        assert row["glo30"] > row["aw3d30"] > row["srtm"]
    gap_0 = float(piv.loc[0, "glo30"] - piv.loc[0, "srtm"])
    gap_2000 = float(piv.loc[2000, "glo30"] - piv.loc[2000, "srtm"])
    assert gap_2000 > gap_0
