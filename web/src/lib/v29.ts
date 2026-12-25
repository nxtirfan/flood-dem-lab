import fs from 'node:fs';
import path from 'node:path';

// Read directly from verified v29 artifacts in ../data/v29/ (zero hardcoded duplicate metrics)
const DATA_DIR = path.resolve(process.cwd(), '..', 'data', 'v29');
const RESULTS_DIR = path.join(DATA_DIR, 'results');

export function parseCsv<T extends Record<string, string>>(filename: string): T[] {
  const raw = fs.readFileSync(path.join(RESULTS_DIR, filename), 'utf-8').replace(/^\uFEFF/, '');
  const lines = raw.trim().split(/\r?\n/);
  const headers = lines[0].split(',').map((h) => h.trim());
  return lines.slice(1).filter(Boolean).map((line) => {
    const vals = line.split(',').map((v) => v.trim());
    const obj: Record<string, string> = {};
    headers.forEach((h, i) => {
      obj[h] = vals[i] ?? '';
    });
    return obj as T;
  });
}

export interface CanonParams {
  n_estimators: number;
  max_depth: number;
  min_samples_leaf: number;
  max_features: string;
  class_weight: string;
  random_state: number;
  n_blocks: number;
  n_folds: number;
  source: string;
}

export const canonParams: CanonParams = JSON.parse(
  fs.readFileSync(path.join(DATA_DIR, 'CANON_PARAMS.json'), 'utf-8')
);

export const manifestCount = fs
  .readFileSync(path.join(DATA_DIR, 'MANIFEST_SHA256.csv'), 'utf-8')
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .filter((line) => line.startsWith('CANON_PARAMS.json,') || line.startsWith('results/')).length;

export const modelLabels: Record<string, string> = {
  RF_v28_Baseline: 'RF Baseline',
  RF_SpatialCV_Tuned: 'RF Tuned',
  ExtraTrees: 'ExtraTrees',
  XGBoost: 'XGBoost',
  LightGBM: 'LightGBM',
  HistGradientBoosting: 'HistGradientBoosting',
  LogisticRegression: 'Logistic Regression',
  MLP_NeuralNet: 'MLP NeuralNet',
};

export interface Exp1RankedRow {
  config_id: string;
  n_estimators: string;
  max_depth: string;
  min_samples_leaf: string;
  max_features: string;
  class_weight: string;
  auc_cv_mean: string;
}

export interface Exp2Row {
  model: string;
  dem: string;
  auc_cv_mean: string;
  auc_cv_std: string;
  auc_oof: string;
  pr_auc_cv_mean: string;
  f1_cv_mean: string;
  acc_cv_mean: string;
  brier_cv_mean: string;
  fit_time_s: string;
  holdout_auc: string;
  holdout_f1_05: string;
  holdout_brier: string;
}

export interface Exp2DemBootRow {
  model: string;
  pair: string;
  delta_obs: string;
  delta_boot_mean: string;
  ci_low: string;
  ci_high: string;
  p_boot: string;
  significant_95: string;
}

export interface Exp2VsRfRow {
  model_vs_rf_base: string;
  dem: string;
  delta_obs: string;
  ci_low: string;
  ci_high: string;
  p_boot: string;
  significant_95: string;
}

export interface Exp3Row {
  experiment: string;
  dem: string;
  n_features: string;
  auc_cv_mean: string;
  auc_cv_std: string;
  f1_cv_mean: string;
  brier_cv_mean: string;
  ece_oof: string;
}

export interface Exp4aRow {
  grid: string;
  n_blocks: string;
  dem: string;
  auc_cv_mean: string;
  auc_cv_std: string;
  f1_cv_mean: string;
  brier_cv_mean: string;
}

export interface Exp4bRow {
  buffer_m: string;
  dem: string;
  auc_cv_mean: string;
  auc_cv_std: string;
  f1_cv_mean: string;
  brier_cv_mean: string;
  train_kept_frac: string;
}

export interface Exp5Row {
  dem: string;
  threshold_strategy: string;
  threshold: string;
  holdout_auc: string;
  holdout_brier: string;
  holdout_ece: string;
  accuracy: string;
  precision: string;
  recall: string;
  f1: string;
}

export interface Exp6Row {
  bridge_config: string;
  onehot_lc: string;
  dem: string;
  auc_cv_mean: string;
  auc_cv_std: string;
  f1_cv_mean: string;
  brier_cv_mean: string;
  ece_oof: string;
}

export const exp1Ranked = parseCsv<Exp1RankedRow>('exp1_rf_tuning_ranked.csv');
export const exp2 = parseCsv<Exp2Row>('exp2_model_comparison.csv');
export const exp2DemBoot = parseCsv<Exp2DemBootRow>('exp2_model_dem_block_bootstrap.csv');
export const exp2VsRf = parseCsv<Exp2VsRfRow>('exp2_model_vs_rf_bootstrap.csv');
export const exp3 = parseCsv<Exp3Row>('exp3_feature_ablation.csv');
export const exp4a = parseCsv<Exp4aRow>('exp4a_spatial_granularity.csv');
export const exp4b = parseCsv<Exp4bRow>('exp4b_buffered_spatial_cv.csv');
export const exp5 = parseCsv<Exp5Row>('exp5_threshold_calibration.csv');
export const exp6 = parseCsv<Exp6Row>('exp6_gee_sklearn_bridge.csv');

export const num = (v: string) => Number.parseFloat(v);
export const f4 = (v: number) => v.toFixed(4);
export const signed = (v: number, digits = 4) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}`;
