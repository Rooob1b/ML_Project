"""Final modeling, Kriging uncertainty, ensemble learning, hold-out evaluation, and interpretability.

Workflow stage (Step 4 — strictly leakage-free):
- Sections 1–4 run exclusively on X_train (84 groups / 1,186 rows) via GroupKFold(n_splits=5):
  safe Step 3 champion reload, SVR_RBF tuning, GPR (Matern 5/2 ARD + WhiteKernel) evaluation,
  out-of-fold Stacking (RidgeCV) and Convex Blending (SLSQP), and CV model selection.
- Sections 5–7 unlock untouched X_test (22 groups / 317 rows) ONCE:
  unified end-to-end leaderboard, 2,000-replicate cluster bootstrap CIs & paired p-value,
  GPR uncertainty calibration, permutation importance + PD/ICE, residual diagnostics,
  per-group failure-mode analysis, and 4 publication-ready 300 DPI figures.
"""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy/sklearn to avoid nested OpenMP/BLAS hangs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, stats
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import statsmodels

try:
    import shap  # type: ignore

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

RANDOM_SEED: int = 42

SCHEMA_COLUMNS: List[str] = [
    "frequency",
    "angle_of_attack",
    "chord_length",
    "free_stream_velocity",
    "suction_side_displacement_thickness",
    "scaled_sound_pressure_level",
]
FEATURE_COLUMNS: List[str] = SCHEMA_COLUMNS[:-1]
TARGET_COLUMN: str = SCHEMA_COLUMNS[-1]
GROUP_COLUMNS: List[str] = [
    "angle_of_attack",
    "chord_length",
    "free_stream_velocity",
    "suction_side_displacement_thickness",
]

STEP2_LEADERBOARD_ORDER: List[str] = [
    "Dummy_Mean",
    "OLS_Raw",
    "DecisionTree_Regularized",
    "DecisionTree_Unconstrained",
]


class PreFittedEnsembleRegressor(BaseEstimator, RegressorMixin):
    """Lightweight wrapper around pre-fitted base pipelines and a meta-combiner."""

    def __init__(
        self,
        estimators: List[Tuple[str, BaseEstimator]],
        weights: np.ndarray | None = None,
        meta_estimator: BaseEstimator | None = None,
        mode: str = "convex",
    ) -> None:
        self.estimators = estimators
        self.weights = weights
        self.meta_estimator = meta_estimator
        self.mode = mode

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "PreFittedEnsembleRegressor":
        """No-op fit preserving OOF-trained meta-combiner and pre-fitted base models."""
        self.is_fitted_ = True
        return self

    def _base_prediction_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Collect column-stacked predictions from all base pipelines."""
        preds = [np.asarray(est.predict(X), dtype=float) for _, est in self.estimators]
        return np.column_stack(preds)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict target SPL using either convex weights or fitted meta-estimator."""
        Z = self._base_prediction_matrix(X)
        if self.mode == "stacking" and self.meta_estimator is not None:
            return np.asarray(self.meta_estimator.predict(Z), dtype=float)
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=float)
            return np.asarray(Z @ w, dtype=float)
        raise ValueError("PreFittedEnsembleRegressor requires weights or meta_estimator.")


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for Python stdlib and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def print_environment_versions() -> None:
    """Print pinned library versions for reproducibility and requirements.txt verification."""
    print("=" * 78)
    print("0. ENVIRONMENT STABILITY & PINNED LIBRARY VERSIONS")
    print("=" * 78)
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": sns.__version__,
        "statsmodels": statsmodels.__version__,
        "joblib": joblib.__version__,
        "shap": getattr(shap, "__version__", "not installed") if HAS_SHAP else "not installed",
    }
    for pkg, ver in versions.items():
        print(f"  {pkg:<14s}: {ver}")
    print(
        f"  Thread guards : OMP={os.environ.get('OMP_NUM_THREADS')}, "
        f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')}, "
        f"MKL={os.environ.get('MKL_NUM_THREADS')}"
    )


def resolve_paths() -> Dict[str, Path]:
    """Resolve repository paths dynamically from script location."""
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    figures_dir = project_root / "report" / "figures"
    tables_dir = project_root / "report" / "tables"
    models_dir = project_root / "models"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return {
        "project_root": project_root,
        "src_dir": src_dir,
        "step3_script": src_dir / "03_feature_engineering_and_modeling.py",
        "data_path": project_root / "data" / "airfoil_self_noise.dat",
        "figures_dir": figures_dir,
        "tables_dir": tables_dir,
        "models_dir": models_dir,
        "baseline_csv": tables_dir / "baseline_results.csv",
        "tuned_cv_csv": tables_dir / "tuned_models_cv.csv",
        "champion_joblib": models_dir / "champion_pipeline.joblib",
        "champion_meta": models_dir / "champion_metadata.json",
    }


def load_step3_feature_engineer(step3_path: Path) -> type:
    """Load AeroacousticFeatureEngineer from Step 3 and bind to __main__ for joblib."""
    spec = importlib.util.spec_from_file_location("step3_modeling", step3_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {step3_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step3_modeling"] = module
    spec.loader.exec_module(module)
    feat_cls = getattr(module, "AeroacousticFeatureEngineer")
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        setattr(main_mod, "AeroacousticFeatureEngineer", feat_cls)
        feat_cls.__module__ = "__main__"
    return feat_cls


def load_dataset_and_groups(
    data_path: Path,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the 1,503-row dataset with exact Step 1-3 schema and 106 config groups."""
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=SCHEMA_COLUMNS)
    assert df.shape == (1503, 6), f"Expected shape (1503, 6), got {df.shape}"
    assert int(df.isna().sum().sum()) == 0, "Unexpected missing values in raw dataset."

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    groups = df.groupby(GROUP_COLUMNS, sort=False).ngroup()
    assert groups.nunique() == 106, f"Expected 106 unique groups, got {groups.nunique()}"
    return X, y, groups


def split_holdout_by_group(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = 0.20,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Replicate exact GroupShuffleSplit yielding 84 train groups and 22 test groups."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()
    groups_train = groups.iloc[train_idx].copy()
    groups_test = groups.iloc[test_idx].copy()

    assert set(groups_train).isdisjoint(set(groups_test)), (
        "Data leakage detected: train and test groups overlap!"
    )
    assert len(X_train) == 1186 and groups_train.nunique() == 84
    assert len(X_test) == 317 and groups_test.nunique() == 22

    print("\n" + "=" * 78)
    print("1. REPRODUCIBLE LOADING, EXACT SPLIT & SAFE CHAMPION DESERIALIZATION")
    print("=" * 78)
    print(f"Train split: {len(X_train)} rows, {groups_train.nunique()} groups")
    print(f"Test split : {len(X_test)} rows, {groups_test.nunique()} groups [LOCKED UNTIL SEC 5]")
    print("Disjointness check: PASS")
    return X_train, X_test, y_train, y_test, groups_train, groups_test


def load_and_verify_step3_champion(
    champion_joblib: Path,
    champion_meta_path: Path,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Deserialize Step 3 champion pipeline and verify its 5-fold GroupKFold RMSE."""
    with open(champion_meta_path, "r", encoding="utf-8") as f:
        champion_meta: Dict[str, Any] = json.load(f)

    champion_pipe: Pipeline = joblib.load(champion_joblib)
    cv = GroupKFold(n_splits=5)
    res = cross_validate(
        clone(champion_pipe),
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    recomputed_rmse = float((-res["test_score"]).mean())
    expected_rmse = float(champion_meta["cv_metrics"]["cv_val_rmse"])
    diff = abs(recomputed_rmse - expected_rmse)
    assert diff <= 0.005, (
        f"Loaded champion CV RMSE {recomputed_rmse:.4f} deviates from Step 3 "
        f"{expected_rmse:.4f} by {diff:.4f} (> 0.005 dB)."
    )
    print(
        f"Loaded Step 3 champion ({champion_meta['champion_model']}): "
        f"5-fold GroupKFold RMSE = {recomputed_rmse:.4f} dB "
        f"(Step 3 ref = {expected_rmse:.4f} dB, diff = {diff:.6f} dB) -> VERIFIED"
    )
    return champion_pipe, champion_meta


def compute_cv_metrics_from_folds(
    train_rmses: Sequence[float],
    val_rmses: Sequence[float],
    val_maes: Sequence[float],
    val_r2s: Sequence[float],
) -> Dict[str, float]:
    """Aggregate per-fold CV metrics into Step 3/4 summary statistics."""
    tr_mean = max(0.0, float(np.mean(train_rmses)))
    val_mean = float(np.mean(val_rmses))
    return {
        "cv_train_rmse": tr_mean,
        "cv_val_rmse": val_mean,
        "cv_val_rmse_std": float(np.std(val_rmses, ddof=1)),
        "cv_val_mae": float(np.mean(val_maes)),
        "cv_val_r2": float(np.mean(val_r2s)),
        "overfit_gap_rmse": val_mean - tr_mean,
    }


def evaluate_svr_tuning(
    feature_engineer_cls: type,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Tuple[Pipeline, Dict[str, Any], Dict[str, float]]:
    """Tune SVR(RBF) strictly on X_train using 5-fold GroupKFold RandomizedSearchCV."""
    print("\n" + "=" * 78)
    print("2. SMOOTH NON-TREE LEARNER TUNING ON X_TRAIN (SVR_RBF)")
    print("=" * 78)
    base_pipe = Pipeline(
        [
            ("physics", feature_engineer_cls()),
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf")),
        ]
    )
    param_distributions = {
        "model__C": [10.0, 30.0, 100.0, 300.0, 1000.0],
        "model__gamma": ["scale", 0.01, 0.03, 0.05, 0.1, 0.2],
        "model__epsilon": [0.05, 0.1, 0.2, 0.5],
    }
    cv = GroupKFold(n_splits=5)
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_distributions,
        n_iter=30,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=1,
        refit=False,
    )
    search.fit(X_train, y_train, groups=groups_train)

    best_params: Dict[str, Any] = dict(search.best_params_)
    best_svr_pipe = clone(base_pipe).set_params(**best_params)

    res = cross_validate(
        best_svr_pipe,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        return_train_score=True,
        n_jobs=1,
    )
    metrics = compute_cv_metrics_from_folds(
        train_rmses=-res["train_rmse"],
        val_rmses=-res["test_rmse"],
        val_maes=-res["test_mae"],
        val_r2s=res["test_r2"],
    )
    print(f"Best SVR_RBF params : {best_params}")
    print(
        f"SVR_RBF_Tuned CV    : Train RMSE={metrics['cv_train_rmse']:.4f} dB | "
        f"Val RMSE={metrics['cv_val_rmse']:.4f} ± {metrics['cv_val_rmse_std']:.4f} dB | "
        f"MAE={metrics['cv_val_mae']:.4f} dB | R2={metrics['cv_val_r2']:.4f} | "
        f"Gap={metrics['overfit_gap_rmse']:.4f} dB"
    )
    return best_svr_pipe, best_params, metrics


def build_gpr_pipeline(feature_engineer_cls: type) -> Pipeline:
    """Construct physics-informed Matern 5/2 ARD + WhiteKernel Kriging pipeline."""
    n_physics_features = len(feature_engineer_cls.ALL_FEATURES)
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
        length_scale=np.ones(n_physics_features),
        length_scale_bounds=(1e-2, 1e5),
        nu=2.5,
    ) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-4, 1e2))
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=RANDOM_SEED,
    )
    return Pipeline(
        [
            ("physics", feature_engineer_cls()),
            ("scaler", StandardScaler()),
            ("model", gpr),
        ]
    )


def predict_gpr_with_std(
    fitted_gpr_pipe: Pipeline,
    X: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GPR predictive mean and standard deviation through its fitted pipeline."""
    X_trans = fitted_gpr_pipe[:-1].transform(X)
    y_pred, y_std = fitted_gpr_pipe[-1].predict(X_trans, return_std=True)
    return np.asarray(y_pred, dtype=float), np.asarray(y_std, dtype=float)


def evaluate_gpr_kriging(
    feature_engineer_cls: type,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Tuple[Pipeline, Pipeline, Dict[str, float], np.ndarray, pd.DataFrame]:
    """Evaluate GPR_MaternARD via 5-fold GroupKFold and fit on full X_train for ARD."""
    print("\n" + "=" * 78)
    print("3. OUT-OF-SYLLABUS MODEL: GAUSSIAN PROCESS REGRESSOR (MATERN 5/2 ARD KRIGING)")
    print("=" * 78)
    gpr_template = build_gpr_pipeline(feature_engineer_cls)
    cv = GroupKFold(n_splits=5)

    oof_preds = np.empty(len(X_train), dtype=float)
    train_rmses: List[float] = []
    val_rmses: List[float] = []
    val_maes: List[float] = []
    val_r2s: List[float] = []
    val_cov95: List[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups=groups_train), start=1
    ):
        fold_pipe = clone(gpr_template)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        fold_pipe.fit(X_tr, y_tr)
        y_tr_pred, _ = predict_gpr_with_std(fold_pipe, X_tr)
        y_va_pred, y_va_std = predict_gpr_with_std(fold_pipe, X_va)

        oof_preds[val_idx] = y_va_pred
        tr_rmse = float(root_mean_squared_error(y_tr, y_tr_pred))
        va_rmse = float(root_mean_squared_error(y_va, y_va_pred))
        va_mae = float(mean_absolute_error(y_va, y_va_pred))
        va_r2 = float(r2_score(y_va, y_va_pred))
        cov95 = float(np.mean(np.abs(y_va.to_numpy() - y_va_pred) <= 1.96 * y_va_std))

        train_rmses.append(tr_rmse)
        val_rmses.append(va_rmse)
        val_maes.append(va_mae)
        val_r2s.append(va_r2)
        val_cov95.append(cov95)
        print(
            f"  Fold {fold_idx}: Val RMSE={va_rmse:.4f} dB, MAE={va_mae:.4f} dB, "
            f"R2={va_r2:.4f}, 95% PI Cov={100.0 * cov95:.1f}%"
        )

    cv_metrics = compute_cv_metrics_from_folds(train_rmses, val_rmses, val_maes, val_r2s)
    cv_metrics["cv_val_pi95_coverage"] = float(np.mean(val_cov95))
    cv_metrics["cv_val_pi95_coverage_std"] = float(np.std(val_cov95, ddof=1))
    print(
        f"GPR_MaternARD CV    : Train RMSE={cv_metrics['cv_train_rmse']:.4f} dB | "
        f"Val RMSE={cv_metrics['cv_val_rmse']:.4f} ± {cv_metrics['cv_val_rmse_std']:.4f} dB | "
        f"MAE={cv_metrics['cv_val_mae']:.4f} dB | R2={cv_metrics['cv_val_r2']:.4f} | "
        f"95% PI Cov={100.0 * cv_metrics['cv_val_pi95_coverage']:.1f}%"
    )

    fitted_gpr = clone(gpr_template)
    fitted_gpr.fit(X_train, y_train)
    gpr_est: GaussianProcessRegressor = fitted_gpr.named_steps["model"]
    opt_kernel = gpr_est.kernel_
    const_val = float(opt_kernel.k1.k1.constant_value)
    length_scales = np.asarray(opt_kernel.k1.k2.length_scale, dtype=float)
    noise_level = float(opt_kernel.k2.noise_level)

    feat_names = list(feature_engineer_cls.ALL_FEATURES)
    ard_df = pd.DataFrame(
        {
            "feature": feat_names,
            "ard_length_scale": length_scales,
            "inverse_length_scale": 1.0 / length_scales,
        }
    ).sort_values("ard_length_scale", ascending=True, ignore_index=True)
    ard_df["sensitivity_rank"] = np.arange(1, len(ard_df) + 1)
    ard_df["constant_kernel_variance"] = const_val
    ard_df["white_kernel_noise_level"] = noise_level

    print(f"Learned Kernel      : {opt_kernel}")
    print("Top ARD Physical Sensitivities (smallest length scale = highest sensitivity):")
    for _, row in ard_df.head(6).iterrows():
        print(
            f"  #{int(row['sensitivity_rank']):2d} {row['feature']:<36s} "
            f"l = {row['ard_length_scale']:.4f}"
        )

    return gpr_template, fitted_gpr, cv_metrics, oof_preds, ard_df


def build_base_model_pipelines(
    feature_engineer_cls: type,
    champion_meta: Dict[str, Any],
    tuned_cv_csv: Path,
    svr_template: Pipeline,
    gpr_template: Pipeline,
) -> Dict[str, Pipeline]:
    """Instantiate the 4 genuinely distinct base pipelines from Step 3 & Step 4."""
    hgb_raw_params = champion_meta["best_params"]
    hgb_params = {k.replace("model__", ""): v for k, v in hgb_raw_params.items()}
    hgb_pipe = Pipeline(
        [
            ("physics", feature_engineer_cls()),
            ("model", HistGradientBoostingRegressor(**hgb_params, random_state=RANDOM_SEED)),
        ]
    )

    tuned_df = pd.read_csv(tuned_cv_csv)
    et_row = tuned_df.loc[tuned_df["model"] == "ExtraTrees_Tuned"].iloc[0]
    et_raw_params = json.loads(str(et_row["best_params"]))
    et_params = {k.replace("model__", ""): v for k, v in et_raw_params.items()}
    et_pipe = Pipeline(
        [
            ("physics", feature_engineer_cls()),
            (
                "model",
                ExtraTreesRegressor(**et_params, random_state=RANDOM_SEED, n_jobs=1),
            ),
        ]
    )

    return {
        "HistGradientBoosting_Tuned": hgb_pipe,
        "ExtraTrees_Tuned": et_pipe,
        "SVR_RBF_Tuned": clone(svr_template),
        "GPR_MaternARD": clone(gpr_template),
    }


def _fit_convex_weights(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve non-negative simplex weights minimizing RMSE(y, Z @ w) via SLSQP."""
    n_models = Z.shape[1]
    w0 = np.full(n_models, 1.0 / n_models, dtype=float)
    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    def objective(w: np.ndarray) -> float:
        diff = y - Z @ w
        return float(np.sqrt(np.mean(diff * diff)))

    res = optimize.minimize(
        objective,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Convex blend optimization failed: {res.message}")
    w = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
    return w / np.sum(w)


def run_leakage_free_ensembling(
    base_templates: Dict[str, Pipeline],
    svr_cv_metrics: Dict[str, float],
    gpr_cv_metrics: Dict[str, float],
    gpr_oof_preds: np.ndarray,
    fitted_gpr: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    tables_dir: Path,
    models_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, BaseEstimator], str, BaseEstimator]:
    """Generate strict 5-fold GroupKFold OOF predictions, evaluate meta-learners, save best."""
    print("\n" + "=" * 78)
    print("4. LEAKAGE-FREE HETEROGENEOUS ENSEMBLING (STRICTLY ON X_TRAIN)")
    print("=" * 78)
    cv = GroupKFold(n_splits=5)
    splits = list(cv.split(X_train, y_train, groups=groups_train))

    base_order = list(base_templates.keys())
    oof_matrix = np.empty((len(X_train), len(base_order)), dtype=float)
    cv_rows: List[Dict[str, Any]] = []

    family_map = {
        "HistGradientBoosting_Tuned": "GradientBoosting (Tree)",
        "ExtraTrees_Tuned": "RandomizedTrees (Bagging)",
        "SVR_RBF_Tuned": "KernelMargin (SVR)",
        "GPR_MaternARD": "GaussianProcess (Kriging)",
    }

    for col_idx, name in enumerate(base_order):
        if name == "GPR_MaternARD":
            oof_matrix[:, col_idx] = gpr_oof_preds
            m = gpr_cv_metrics
        else:
            tr_rmses: List[float] = []
            va_rmses: List[float] = []
            va_maes: List[float] = []
            va_r2s: List[float] = []
            for tr_idx, val_idx in splits:
                pipe = clone(base_templates[name])
                X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
                pipe.fit(X_tr, y_tr)
                p_tr = pipe.predict(X_tr)
                p_va = pipe.predict(X_va)
                oof_matrix[val_idx, col_idx] = p_va
                tr_rmses.append(float(root_mean_squared_error(y_tr, p_tr)))
                va_rmses.append(float(root_mean_squared_error(y_va, p_va)))
                va_maes.append(float(mean_absolute_error(y_va, p_va)))
                va_r2s.append(float(r2_score(y_va, p_va)))
            m = compute_cv_metrics_from_folds(tr_rmses, va_rmses, va_maes, va_r2s)

        cv_rows.append(
            {
                "model": name,
                "family": family_map[name],
                "cv_train_rmse": m["cv_train_rmse"],
                "cv_val_rmse": m["cv_val_rmse"],
                "cv_val_rmse_std": m["cv_val_rmse_std"],
                "cv_val_mae": m["cv_val_mae"],
                "cv_val_r2": m["cv_val_r2"],
                "overfit_gap_rmse": m["overfit_gap_rmse"],
            }
        )

    y_arr = y_train.to_numpy(dtype=float)

    # Strictly out-of-group CV evaluation of Stacking_Ridge on OOF predictions
    ridge_alphas = np.logspace(-3, 3, 25)
    sr_tr, sr_va, sr_mae, sr_r2 = [], [], [], []
    cb_tr, cb_va, cb_mae, cb_r2 = [], [], [], []

    for tr_idx, val_idx in splits:
        Z_tr, y_tr = oof_matrix[tr_idx], y_arr[tr_idx]
        Z_va, y_va = oof_matrix[val_idx], y_arr[val_idx]

        ridge = RidgeCV(alphas=ridge_alphas)
        ridge.fit(Z_tr, y_tr)
        sr_tr.append(float(root_mean_squared_error(y_tr, ridge.predict(Z_tr))))
        p_sr = ridge.predict(Z_va)
        sr_va.append(float(root_mean_squared_error(y_va, p_sr)))
        sr_mae.append(float(mean_absolute_error(y_va, p_sr)))
        sr_r2.append(float(r2_score(y_va, p_sr)))

        w_fold = _fit_convex_weights(Z_tr, y_tr)
        cb_tr.append(float(root_mean_squared_error(y_tr, Z_tr @ w_fold)))
        p_cb = Z_va @ w_fold
        cb_va.append(float(root_mean_squared_error(y_va, p_cb)))
        cb_mae.append(float(mean_absolute_error(y_va, p_cb)))
        cb_r2.append(float(r2_score(y_va, p_cb)))

    sr_metrics = compute_cv_metrics_from_folds(sr_tr, sr_va, sr_mae, sr_r2)
    cb_metrics = compute_cv_metrics_from_folds(cb_tr, cb_va, cb_mae, cb_r2)

    # Fit full-train meta-learners on complete OOF matrix
    full_ridge = RidgeCV(alphas=ridge_alphas).fit(oof_matrix, y_arr)
    full_convex_weights = _fit_convex_weights(oof_matrix, y_arr)

    ridge_weight_str = ", ".join(
        f"{n}={c:.4f}" for n, c in zip(base_order, full_ridge.coef_)
    ) + f", intercept={full_ridge.intercept_:.4f}, alpha={full_ridge.alpha_:.4f}"
    convex_weight_str = ", ".join(
        f"{n}={w:.4f}" for n, w in zip(base_order, full_convex_weights)
    )

    cv_rows.append(
        {
            "model": "Stacking_Ridge",
            "family": "HeterogeneousStack (RidgeCV)",
            **sr_metrics,
            "meta_weights": ridge_weight_str,
        }
    )
    cv_rows.append(
        {
            "model": "Ensemble_ConvexBlend",
            "family": "ConvexBlend (SLSQP)",
            **cb_metrics,
            "meta_weights": convex_weight_str,
        }
    )

    cv_df = pd.DataFrame(cv_rows)
    if "meta_weights" not in cv_df.columns:
        cv_df["meta_weights"] = ""
    cv_df["meta_weights"] = cv_df["meta_weights"].fillna("")
    cv_df = cv_df.sort_values("cv_val_rmse", ascending=True, ignore_index=True)

    cv_csv = tables_dir / "step4_cv_comparison.csv"
    cv_df.to_csv(cv_csv, index=False)

    print("5-Fold GroupKFold CV Comparison (X_train only):")
    for _, row in cv_df.iterrows():
        print(
            f"  {row['model']:<28s} | Val RMSE={row['cv_val_rmse']:.4f} ± "
            f"{row['cv_val_rmse_std']:.4f} | MAE={row['cv_val_mae']:.4f} | "
            f"R2={row['cv_val_r2']:.4f} | Gap={row['overfit_gap_rmse']:.4f}"
        )
    print(f"Stacking_Ridge weights     : {ridge_weight_str}")
    print(f"Ensemble_ConvexBlend w     : {convex_weight_str}")
    print(f"Saved Step 4 CV table      -> {cv_csv}")

    # Fit all 4 base models on full X_train, y_train (reuse already-fitted GPR)
    fitted_models: Dict[str, BaseEstimator] = {}
    for name in base_order:
        if name == "GPR_MaternARD":
            fitted_models[name] = fitted_gpr
        else:
            est = clone(base_templates[name])
            est.fit(X_train, y_train)
            fitted_models[name] = est

    base_pairs = [(n, fitted_models[n]) for n in base_order]
    fitted_models["Stacking_Ridge"] = PreFittedEnsembleRegressor(
        estimators=base_pairs, meta_estimator=full_ridge, mode="stacking"
    ).fit(X_train, y_train)
    fitted_models["Ensemble_ConvexBlend"] = PreFittedEnsembleRegressor(
        estimators=base_pairs, weights=full_convex_weights, mode="convex"
    ).fit(X_train, y_train)

    best_model_name = str(cv_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    final_model_path = models_dir / "final_best_model.joblib"
    joblib.dump(best_model, final_model_path)
    reloaded_best = joblib.load(final_model_path)
    assert np.allclose(
        reloaded_best.predict(X_train.iloc[:5]),
        best_model.predict(X_train.iloc[:5]),
    )
    print(f"Selected final winner (lowest X_train CV RMSE): {best_model_name}")
    print(f"Saved & verified winning final model -> {final_model_path}")

    return cv_df, fitted_models, best_model_name, best_model


def cluster_bootstrap_rmse(
    y_test: pd.Series,
    preds_dict: Dict[str, np.ndarray],
    groups_test: pd.Series,
    best_model_name: str,
    n_bootstrap: int = 2000,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[str, Tuple[float, float]], float]:
    """Resample the 22 test airfoil groups with replacement to compute 95% CIs & p-value."""
    rng = np.random.default_rng(seed)
    unique_groups = np.sort(groups_test.unique())
    n_groups = len(unique_groups)
    group_indices = {g: np.where(groups_test.to_numpy() == g)[0] for g in unique_groups}
    y_arr = y_test.to_numpy(dtype=float)

    model_names = list(preds_dict.keys())
    boot_rmses: Dict[str, np.ndarray] = {
        name: np.empty(n_bootstrap, dtype=float) for name in model_names
    }

    for b in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_indices[g] for g in sampled_groups])
        y_b = y_arr[idx]
        for name in model_names:
            err = y_b - preds_dict[name][idx]
            boot_rmses[name][b] = float(np.sqrt(np.mean(err * err)))

    ci_dict: Dict[str, Tuple[float, float]] = {}
    for name in model_names:
        lo, hi = np.percentile(boot_rmses[name], [2.5, 97.5])
        ci_dict[name] = (float(lo), float(hi))

    if best_model_name == "HistGradientBoosting_Tuned":
        p_value = 1.0
    else:
        diffs = boot_rmses[best_model_name] - boot_rmses["HistGradientBoosting_Tuned"]
        p_neg = float(np.mean(diffs <= 0.0))
        p_pos = float(np.mean(diffs >= 0.0))
        p_value = float(min(1.0, 2.0 * min(p_neg, p_pos)))

    return ci_dict, p_value


def evaluate_holdout_test_and_calibration(
    fitted_models: Dict[str, BaseEstimator],
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups_test: pd.Series,
    baseline_csv: Path,
    ard_df: pd.DataFrame,
    gpr_cv_metrics: Dict[str, float],
    tables_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]], Tuple[np.ndarray, np.ndarray]]:
    """Evaluate all Step 4 candidates + Step 2 baselines ONCE on untouched X_test."""
    print("\n" + "=" * 78)
    print("5. SINGLE HOLD-OUT TEST UNLOCK (X_TEST: 22 UNSEEN GROUPS / 317 ROWS)")
    print("=" * 78)

    y_arr = y_test.to_numpy(dtype=float)
    step4_order = [
        "HistGradientBoosting_Tuned",
        "ExtraTrees_Tuned",
        "SVR_RBF_Tuned",
        "GPR_MaternARD",
        "Stacking_Ridge",
        "Ensemble_ConvexBlend",
    ]
    preds_dict: Dict[str, np.ndarray] = {}
    gpr_std_test: np.ndarray | None = None

    for name in step4_order:
        if name == "GPR_MaternARD":
            y_pred, gpr_std = predict_gpr_with_std(fitted_models[name], X_test)  # type: ignore[arg-type]
            preds_dict[name] = y_pred
            gpr_std_test = gpr_std
        else:
            preds_dict[name] = np.asarray(fitted_models[name].predict(X_test), dtype=float)

    assert gpr_std_test is not None
    ci_dict, p_vs_hgb = cluster_bootstrap_rmse(
        y_test, preds_dict, groups_test, best_model_name, n_bootstrap=2000, seed=RANDOM_SEED
    )

    baseline_df = pd.read_csv(baseline_csv).set_index("model")
    ols_rmse = float(baseline_df.loc["OLS_Raw", "test_rmse"])
    dt_reg_rmse = float(baseline_df.loc["DecisionTree_Regularized", "test_rmse"])

    rows: List[Dict[str, Any]] = []
    for name in STEP2_LEADERBOARD_ORDER:
        b = baseline_df.loc[name]
        t_rmse = float(b["test_rmse"])
        rows.append(
            {
                "model": name,
                "stage": "Step 2 Baseline",
                "test_rmse": t_rmse,
                "bootstrap_ci95_low": np.nan,
                "bootstrap_ci95_high": np.nan,
                "test_mae": float(b["test_mae"]),
                "test_r2": float(b["test_r2"]),
                "max_abs_error_db": np.nan,
                "pct_rmse_red_vs_ols_raw": 100.0 * (ols_rmse - t_rmse) / ols_rmse,
                "pct_rmse_red_vs_dt_reg": 100.0 * (dt_reg_rmse - t_rmse) / dt_reg_rmse,
            }
        )

    for name in step4_order:
        p = preds_dict[name]
        t_rmse = float(root_mean_squared_error(y_arr, p))
        t_mae = float(mean_absolute_error(y_arr, p))
        t_r2 = float(r2_score(y_arr, p))
        max_err = float(np.max(np.abs(y_arr - p)))
        lo, hi = ci_dict[name]
        rows.append(
            {
                "model": name,
                "stage": "Step 4 Final",
                "test_rmse": t_rmse,
                "bootstrap_ci95_low": lo,
                "bootstrap_ci95_high": hi,
                "test_mae": t_mae,
                "test_r2": t_r2,
                "max_abs_error_db": max_err,
                "pct_rmse_red_vs_ols_raw": 100.0 * (ols_rmse - t_rmse) / ols_rmse,
                "pct_rmse_red_vs_dt_reg": 100.0 * (dt_reg_rmse - t_rmse) / dt_reg_rmse,
            }
        )

    eval_df = pd.DataFrame(rows)
    eval_csv = tables_dir / "final_test_evaluation.csv"
    eval_df.to_csv(eval_csv, index=False)

    print("Unified End-to-End Hold-Out Test Leaderboard:")
    for _, row in eval_df.iterrows():
        ci_txt = (
            f"[{row['bootstrap_ci95_low']:.3f}, {row['bootstrap_ci95_high']:.3f}]"
            if pd.notna(row["bootstrap_ci95_low"])
            else "      N/A       "
        )
        max_txt = (
            f"{row['max_abs_error_db']:.3f}" if pd.notna(row["max_abs_error_db"]) else "  N/A"
        )
        print(
            f"  {row['model']:<28s} | RMSE={row['test_rmse']:.4f} {ci_txt} | "
            f"MAE={row['test_mae']:.4f} | R2={row['test_r2']:.4f} | "
            f"MaxErr={max_txt} | vs OLS={row['pct_rmse_red_vs_ols_raw']:+.1f}%"
        )

    print(
        f"\nCluster-Bootstrap Paired Significance Test ({best_model_name} vs "
        f"HistGradientBoosting_Tuned, B=2000 over 22 groups): p = {p_vs_hgb:.4f}"
    )

    # GPR Uncertainty Calibration on X_test
    abs_err_gpr = np.abs(y_arr - preds_dict["GPR_MaternARD"])
    cov68 = float(np.mean(abs_err_gpr <= 1.0 * gpr_std_test))
    cov95 = float(np.mean(abs_err_gpr <= 1.96 * gpr_std_test))
    mean_width95 = float(np.mean(2.0 * 1.96 * gpr_std_test))
    spearman_rho, spearman_p = stats.spearmanr(abs_err_gpr, gpr_std_test)

    print("\nGPR Uncertainty Calibration (X_test):")
    print(f"  68% PI Empirical Coverage (±1.00σ) : {100.0 * cov68:.2f}%")
    print(f"  95% PI Empirical Coverage (±1.96σ) : {100.0 * cov95:.2f}%")
    print(f"  Mean 95% PI Width                  : {mean_width95:.4f} dB")
    print(
        f"  Spearman(|error|, sigma)           : rho = {spearman_rho:.4f} (p = {spearman_p:.4e})"
    )

    # Export combined ARD + Uncertainty Calibration table
    ard_records = [
        {
            "record_type": "ard_length_scale",
            "name": str(r["feature"]),
            "value": float(r["ard_length_scale"]),
            "secondary_value": float(r["inverse_length_scale"]),
            "detail": f"sensitivity_rank={int(r['sensitivity_rank'])}",
        }
        for _, r in ard_df.iterrows()
    ]
    cal_records = [
        {
            "record_type": "kernel_hyperparameter",
            "name": "constant_kernel_variance",
            "value": float(ard_df["constant_kernel_variance"].iloc[0]),
            "secondary_value": np.nan,
            "detail": "Signal variance of Matern 5/2 ARD kernel",
        },
        {
            "record_type": "kernel_hyperparameter",
            "name": "white_kernel_noise_level",
            "value": float(ard_df["white_kernel_noise_level"].iloc[0]),
            "secondary_value": np.nan,
            "detail": "Aleatoric observation noise variance (dB^2)",
        },
        {
            "record_type": "cv_calibration",
            "name": "cv_pi95_empirical_coverage",
            "value": float(gpr_cv_metrics["cv_val_pi95_coverage"]),
            "secondary_value": float(gpr_cv_metrics["cv_val_pi95_coverage_std"]),
            "detail": "5-fold GroupKFold mean +/- SD coverage on X_train",
        },
        {
            "record_type": "test_calibration",
            "name": "test_pi68_empirical_coverage",
            "value": cov68,
            "secondary_value": 0.6827,
            "detail": "Nominal 68.3% coverage (+/- 1.00 sigma) on X_test",
        },
        {
            "record_type": "test_calibration",
            "name": "test_pi95_empirical_coverage",
            "value": cov95,
            "secondary_value": 0.9500,
            "detail": "Nominal 95.0% coverage (+/- 1.96 sigma) on X_test",
        },
        {
            "record_type": "test_calibration",
            "name": "test_mean_pi95_width_db",
            "value": mean_width95,
            "secondary_value": np.nan,
            "detail": "Mean 2 * 1.96 * sigma width in dB on X_test",
        },
        {
            "record_type": "test_calibration",
            "name": "test_spearman_abs_err_vs_std",
            "value": float(spearman_rho),
            "secondary_value": float(spearman_p),
            "detail": "secondary_value=two-sided p-value",
        },
        {
            "record_type": "significance_test",
            "name": f"cluster_bootstrap_p_{best_model_name}_vs_HGB",
            "value": p_vs_hgb,
            "secondary_value": 2000.0,
            "detail": "Paired two-sided cluster bootstrap over 22 test groups",
        },
    ]
    gpr_out_df = pd.DataFrame(ard_records + cal_records)
    gpr_csv = tables_dir / "gpr_uncertainty_and_ard.csv"
    gpr_out_df.to_csv(gpr_csv, index=False)
    print(f"Saved Hold-out Evaluation Table -> {eval_csv}")
    print(f"Saved GPR ARD & Calibration Table -> {gpr_csv}")

    return eval_df, preds_dict, ci_dict, (preds_dict["GPR_MaternARD"], gpr_std_test)


def run_interpretability_and_failure_analysis(
    best_model_name: str,
    best_model: BaseEstimator,
    hgb_pipe: Pipeline,
    y_pred_best: np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups_test: pd.Series,
    tables_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute permutation importance, residual diagnostics, and 22-group failure table."""
    print("\n" + "=" * 78)
    print("6. PHYSICAL INTERPRETABILITY & FAILURE-MODE ANALYSIS (ON X_TEST)")
    print("=" * 78)

    # 6A. Permutation Importance on 5 raw inputs (winning final model)
    perm_raw = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=30,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    raw_imp_df = pd.DataFrame(
        {
            "scope": f"raw_inputs_{best_model_name}",
            "feature": list(X_test.columns),
            "rmse_increase_mean_db": perm_raw.importances_mean,
            "rmse_increase_std_db": perm_raw.importances_std,
        }
    ).sort_values("rmse_increase_mean_db", ascending=False, ignore_index=True)

    # 6B. Permutation Importance on 12 physics features (HistGradientBoosting_Tuned)
    X_test_phys = hgb_pipe.named_steps["physics"].transform(X_test)
    hgb_est = hgb_pipe.named_steps["model"]
    perm_phys = permutation_importance(
        hgb_est,
        X_test_phys,
        y_test,
        n_repeats=30,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    phys_imp_df = pd.DataFrame(
        {
            "scope": "physics_features_HistGradientBoosting_Tuned",
            "feature": list(X_test_phys.columns),
            "rmse_increase_mean_db": perm_phys.importances_mean,
            "rmse_increase_std_db": perm_phys.importances_std,
        }
    ).sort_values("rmse_increase_mean_db", ascending=False, ignore_index=True)

    if HAS_SHAP and shap is not None:
        explainer = shap.TreeExplainer(hgb_est)
        shap_vals = np.asarray(explainer.shap_values(X_test_phys), dtype=float)
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        shap_map = dict(zip(X_test_phys.columns, mean_abs_shap))
        phys_imp_df["mean_abs_treeshap"] = phys_imp_df["feature"].map(shap_map)
        raw_imp_df["mean_abs_treeshap"] = np.nan
        print("TreeSHAP computed for HistGradientBoosting_Tuned.")
    else:
        print("shap not installed -> skipping TreeSHAP gracefully (using Permutation Importance + PD/ICE).")

    perm_all_df = pd.concat([raw_imp_df, phys_imp_df], ignore_index=True)
    perm_csv = tables_dir / "permutation_importance.csv"
    perm_all_df.to_csv(perm_csv, index=False)

    print(f"Permutation Importance (5 raw inputs, {best_model_name}):")
    for _, r in raw_imp_df.iterrows():
        print(
            f"  {r['feature']:<36s}: +{r['rmse_increase_mean_db']:.4f} ± "
            f"{r['rmse_increase_std_db']:.4f} dB"
        )
    print("Top 6 Physics Permutation Importances (HistGradientBoosting_Tuned):")
    for _, r in phys_imp_df.head(6).iterrows():
        print(
            f"  {r['feature']:<36s}: +{r['rmse_increase_mean_db']:.4f} ± "
            f"{r['rmse_increase_std_db']:.4f} dB"
        )

    # 6C. Residual Diagnostics on X_test
    y_arr = y_test.to_numpy(dtype=float)
    residuals = y_arr - y_pred_best
    shapiro_stat, shapiro_p = stats.shapiro(residuals)
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))
    res_skew = float(stats.skew(residuals))
    rho_pred, p_pred = stats.spearmanr(np.abs(residuals), y_pred_best)
    rho_freq, p_freq = stats.spearmanr(np.abs(residuals), X_test["frequency"].to_numpy())

    print(f"\nResidual Diagnostics ({best_model_name} on X_test):")
    print(f"  Mean (bias) = {res_mean:+.4f} dB | Std = {res_std:.4f} dB | Skew = {res_skew:+.4f}")
    print(f"  Shapiro-Wilk W = {shapiro_stat:.4f} (p = {shapiro_p:.4e})")
    print(f"  Spearman(|res|, y_pred)    : rho = {rho_pred:+.4f} (p = {p_pred:.4e})")
    print(f"  Spearman(|res|, frequency) : rho = {rho_freq:+.4f} (p = {p_freq:.4e})")

    # 6D. Per-Group Failure Mode Analysis (all 22 unseen test configurations)
    test_eval_df = X_test.copy()
    test_eval_df["group_id"] = groups_test.to_numpy()
    test_eval_df["y_true"] = y_arr
    test_eval_df["y_pred"] = y_pred_best
    test_eval_df["residual"] = residuals

    group_rows: List[Dict[str, Any]] = []
    for gid, grp in test_eval_df.groupby("group_id", sort=True):
        err = grp["residual"].to_numpy(dtype=float)
        group_rows.append(
            {
                "group_id": int(gid),
                "angle_of_attack": float(grp["angle_of_attack"].iloc[0]),
                "chord_length": float(grp["chord_length"].iloc[0]),
                "free_stream_velocity": float(grp["free_stream_velocity"].iloc[0]),
                "suction_side_displacement_thickness": float(
                    grp["suction_side_displacement_thickness"].iloc[0]
                ),
                "n_freq_points": int(len(grp)),
                "group_rmse": float(np.sqrt(np.mean(err * err))),
                "group_mae": float(np.mean(np.abs(err))),
                "mean_signed_error": float(np.mean(err)),
            }
        )

    groups_df = pd.DataFrame(group_rows).sort_values(
        "group_rmse", ascending=False, ignore_index=True
    )
    worst_csv = tables_dir / "worst_test_configurations.csv"
    groups_df.to_csv(worst_csv, index=False)

    print("\nTop 5 Worst-Predicted Test Configurations:")
    for _, r in groups_df.head(5).iterrows():
        print(
            f"  Group {int(r['group_id']):3d} | alpha={r['angle_of_attack']:5.1f} deg, "
            f"c={r['chord_length']:.4f} m, U={r['free_stream_velocity']:4.1f} m/s, "
            f"delta*={r['suction_side_displacement_thickness']:.5f} m | "
            f"n={int(r['n_freq_points']):2d} | RMSE={r['group_rmse']:.3f} dB, "
            f"Bias={r['mean_signed_error']:+.3f} dB"
        )
    print("Top 5 Best-Predicted Test Configurations:")
    for _, r in groups_df.tail(5).iloc[::-1].iterrows():
        print(
            f"  Group {int(r['group_id']):3d} | alpha={r['angle_of_attack']:5.1f} deg, "
            f"c={r['chord_length']:.4f} m, U={r['free_stream_velocity']:4.1f} m/s, "
            f"delta*={r['suction_side_displacement_thickness']:.5f} m | "
            f"n={int(r['n_freq_points']):2d} | RMSE={r['group_rmse']:.3f} dB, "
            f"Bias={r['mean_signed_error']:+.3f} dB"
        )
    print(f"Saved Permutation Importance -> {perm_csv}")
    print(f"Saved 22-Group Failure Modes -> {worst_csv}")

    return raw_imp_df, phys_imp_df, groups_df


def plot_final_model_progression(
    eval_df: pd.DataFrame,
    best_model_name: str,
    figures_dir: Path,
) -> Path:
    """Save 10_final_model_progression.png across Steps 2–4 with cluster-bootstrap CIs."""
    order = [
        "Dummy_Mean",
        "OLS_Raw",
        "DecisionTree_Regularized",
        "SVR_RBF_Tuned",
        "ExtraTrees_Tuned",
        "HistGradientBoosting_Tuned",
        "GPR_MaternARD",
        "Stacking_Ridge",
        "Ensemble_ConvexBlend",
    ]
    plot_df = eval_df.set_index("model").loc[order].reset_index()
    y_pos = np.arange(len(plot_df))

    colors = []
    for _, r in plot_df.iterrows():
        m = r["model"]
        if m == best_model_name:
            colors.append("#0b6e4f")
        elif r["stage"] == "Step 2 Baseline":
            colors.append("#8d99ae")
        elif m in ("Stacking_Ridge", "Ensemble_ConvexBlend"):
            colors.append("#2a9d8f")
        else:
            colors.append("#1f6f8b")

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    has_ci = plot_df["bootstrap_ci95_low"].notna().to_numpy()
    err_low = np.where(has_ci, plot_df["test_rmse"] - plot_df["bootstrap_ci95_low"], 0.0)
    err_high = np.where(has_ci, plot_df["bootstrap_ci95_high"] - plot_df["test_rmse"], 0.0)

    ax.barh(
        y_pos,
        plot_df["test_rmse"],
        color=colors,
        edgecolor="white",
        height=0.62,
    )
    ax.errorbar(
        plot_df.loc[has_ci, "test_rmse"],
        y_pos[has_ci],
        xerr=[err_low[has_ci], err_high[has_ci]],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.2,
        capsize=3.5,
    )

    for idx, row in plot_df.iterrows():
        val = float(row["test_rmse"])
        if pd.notna(row["bootstrap_ci95_high"]):
            x_txt = float(row["bootstrap_ci95_high"]) + 0.12
            label = (
                f"{val:.2f} dB  "
                f"[{row['bootstrap_ci95_low']:.2f}, {row['bootstrap_ci95_high']:.2f}]"
            )
        else:
            x_txt = val + 0.12
            label = f"{val:.2f} dB"
        weight = "bold" if row["model"] == best_model_name else "normal"
        ax.text(x_txt, idx, label, va="center", fontsize=9.0, fontweight=weight)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, float(plot_df["test_rmse"].max()) + 1.8)
    ax.set_xlabel("Hold-Out Test RMSE (dB) — 22 Unseen Airfoil Configurations", fontsize=10.5)
    ax.set_title(
        "End-to-End Model Progression on Untouched Hold-Out Test Set (with 95% Cluster-Bootstrap CIs)",
        fontsize=11.5,
        pad=12,
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()

    out_path = figures_dir / "10_final_model_progression.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_gpr_uncertainty_spectra(
    groups_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups_test: pd.Series,
    best_model: BaseEstimator,
    best_model_name: str,
    fitted_gpr: Pipeline,
    figures_dir: Path,
) -> Path:
    """Save 11_gpr_uncertainty_spectra.png for 2 lowest-RMSE and 2 highest-RMSE test groups."""
    best_two = groups_df.tail(2).iloc[::-1]
    worst_two = groups_df.head(2)
    selected = pd.concat([best_two, worst_two], ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), sharey=False)
    axes_flat = axes.ravel()

    for ax, (_, grp_meta) in zip(axes_flat, selected.iterrows()):
        gid = int(grp_meta["group_id"])
        mask = groups_test == gid
        X_grp = X_test.loc[mask].sort_values("frequency")
        y_grp = y_test.loc[X_grp.index]

        f_min = float(X_grp["frequency"].min())
        f_max = float(X_grp["frequency"].max())
        freq_grid = np.logspace(np.log10(f_min), np.log10(f_max), 120)
        X_grid = pd.DataFrame(
            {
                "frequency": freq_grid,
                "angle_of_attack": grp_meta["angle_of_attack"],
                "chord_length": grp_meta["chord_length"],
                "free_stream_velocity": grp_meta["free_stream_velocity"],
                "suction_side_displacement_thickness": grp_meta[
                    "suction_side_displacement_thickness"
                ],
            }
        )

        best_grid = np.asarray(best_model.predict(X_grid), dtype=float)
        gpr_mean_grid, gpr_std_grid = predict_gpr_with_std(fitted_gpr, X_grid)

        log_f_obs = np.log10(X_grp["frequency"].to_numpy(dtype=float))
        log_f_grid = np.log10(freq_grid)

        ax.fill_between(
            log_f_grid,
            gpr_mean_grid - 1.96 * gpr_std_grid,
            gpr_mean_grid + 1.96 * gpr_std_grid,
            color="#457b9d",
            alpha=0.22,
            label="GPR 95% PI (±1.96σ)",
        )
        ax.plot(
            log_f_grid,
            gpr_mean_grid,
            color="#1d3557",
            linestyle="--",
            linewidth=1.8,
            label="GPR_MaternARD Mean",
        )
        ax.plot(
            log_f_grid,
            best_grid,
            color="#0b6e4f",
            linewidth=2.0,
            label=f"{best_model_name}",
        )
        ax.scatter(
            log_f_obs,
            y_grp.to_numpy(dtype=float),
            color="#d62828",
            edgecolor="white",
            s=42,
            zorder=5,
            label="Ground Truth (SPL)",
        )

        ax.set_title(
            f"Group {gid} (RMSE={grp_meta['group_rmse']:.2f} dB) | "
            f"α={grp_meta['angle_of_attack']:.1f}°, c={grp_meta['chord_length']:.4f} m, "
            f"U∞={grp_meta['free_stream_velocity']:.1f} m/s, "
            f"δ*={grp_meta['suction_side_displacement_thickness']:.5f} m",
            fontsize=9.2,
        )
        ax.set_xlabel("log10(Frequency [Hz])", fontsize=9.5)
        ax.set_ylabel("Scaled SPL (dB)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Unseen Acoustic Spectra: Lowest-RMSE (Top) vs Highest-RMSE (Bottom) Test Airfoil Groups",
        fontsize=12.0,
        y=0.99,
    )
    fig.tight_layout()

    out_path = figures_dir / "11_gpr_uncertainty_spectra.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_physical_interpretability(
    phys_imp_df: pd.DataFrame,
    hgb_pipe: Pipeline,
    X_test: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Save 12_physical_interpretability.png with Top-10 permutation importance & PD/ICE."""
    top10 = phys_imp_df.head(10).iloc[::-1]
    X_test_phys = hgb_pipe.named_steps["physics"].transform(X_test)
    hgb_est = hgb_pipe.named_steps["model"]

    # Choose the two strongest physical drivers directly from permutation importance
    driver_one = str(phys_imp_df.iloc[0]["feature"])
    driver_two = str(phys_imp_df.iloc[1]["feature"])

    fig = plt.figure(figsize=(13.5, 6.8))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], figure=fig, hspace=0.36, wspace=0.28)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_top_r = fig.add_subplot(gs[0, 1])
    ax_bot_r = fig.add_subplot(gs[1, 1])

    y_pos = np.arange(len(top10))
    ax_left.barh(
        y_pos,
        top10["rmse_increase_mean_db"],
        xerr=top10["rmse_increase_std_db"],
        color="#1f6f8b",
        edgecolor="white",
        capsize=3,
        error_kw={"ecolor": "#111111", "elinewidth": 1.0},
    )
    for idx, (_, r) in enumerate(top10.iterrows()):
        ax_left.text(
            float(r["rmse_increase_mean_db"]) + float(r["rmse_increase_std_db"]) + 0.08,
            idx,
            f"+{r['rmse_increase_mean_db']:.2f} dB",
            va="center",
            fontsize=8.8,
        )
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(top10["feature"], fontsize=9.2)
    ax_left.set_xlabel("Permutation RMSE Increase on X_test (dB)", fontsize=10.0)
    ax_left.set_title(
        "Top 10 Physics Feature Permutation Importance\n(HistGradientBoosting_Tuned, 30 repeats)",
        fontsize=10.8,
    )
    ax_left.set_xlim(
        0.0,
        float((top10["rmse_increase_mean_db"] + top10["rmse_increase_std_db"]).max()) + 1.1,
    )
    ax_left.grid(True, axis="x", linestyle="--", alpha=0.35)

    PartialDependenceDisplay.from_estimator(
        hgb_est,
        X_test_phys,
        features=[driver_one],
        kind="both",
        subsample=60,
        random_state=RANDOM_SEED,
        ax=ax_top_r,
        ice_lines_kw={"color": "#457b9d", "alpha": 0.20, "linewidth": 0.7},
        pd_line_kw={"color": "#d62828", "linewidth": 2.3},
    )
    ax_top_r.set_title(f"PD + ICE: {driver_one}", fontsize=10.4)
    ax_top_r.set_ylabel("Predicted SPL (dB)", fontsize=9.2)
    ax_top_r.grid(True, linestyle="--", alpha=0.35)

    PartialDependenceDisplay.from_estimator(
        hgb_est,
        X_test_phys,
        features=[driver_two],
        kind="both",
        subsample=60,
        random_state=RANDOM_SEED,
        ax=ax_bot_r,
        ice_lines_kw={"color": "#457b9d", "alpha": 0.20, "linewidth": 0.7},
        pd_line_kw={"color": "#d62828", "linewidth": 2.3},
    )
    ax_bot_r.set_title(f"PD + ICE: {driver_two}", fontsize=10.4)
    ax_bot_r.set_ylabel("Predicted SPL (dB)", fontsize=9.2)
    ax_bot_r.grid(True, linestyle="--", alpha=0.35)

    out_path = figures_dir / "12_physical_interpretability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_final_residual_diagnostics(
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
    figures_dir: Path,
) -> Path:
    """Save 13_final_residual_diagnostics.png on X_test for the winning final model."""
    y_arr = y_test.to_numpy(dtype=float)
    residuals = y_arr - y_pred_best
    rmse = float(root_mean_squared_error(y_arr, y_pred_best))
    mae = float(mean_absolute_error(y_arr, y_pred_best))
    r2 = float(r2_score(y_arr, y_pred_best))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    fig.subplots_adjust(wspace=0.22)

    # Left: Actual vs Predicted
    sc1 = ax1.scatter(
        y_arr,
        y_pred_best,
        c=X_test["angle_of_attack"].to_numpy(dtype=float),
        cmap="viridis",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.4,
        s=38,
    )
    lims = [min(float(y_arr.min()), float(y_pred_best.min())) - 1.0,
            max(float(y_arr.max()), float(y_pred_best.max())) + 1.0]
    ax1.plot(lims, lims, "r--", linewidth=1.6, label="Identity (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("Actual Scaled SPL (dB)", fontsize=10.2)
    ax1.set_ylabel("Predicted Scaled SPL (dB)", fontsize=10.2)
    ax1.set_title(f"Actual vs Predicted SPL ({best_model_name})", fontsize=11.0)
    ax1.text(
        0.05,
        0.95,
        f"R² = {r2:.4f}\nRMSE = {rmse:.4f} dB\nMAE = {mae:.4f} dB",
        transform=ax1.transAxes,
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Right: Residuals vs log10(frequency) colored by angle_of_attack
    log_freq = np.log10(X_test["frequency"].to_numpy(dtype=float))
    sc2 = ax2.scatter(
        log_freq,
        residuals,
        c=X_test["angle_of_attack"].to_numpy(dtype=float),
        cmap="viridis",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.4,
        s=38,
    )
    ax2.axhline(0.0, color="#d62828", linestyle="--", linewidth=1.6, label="Zero residual")
    res_sd = float(np.std(residuals, ddof=1))
    ax2.axhline(1.96 * res_sd, color="#555555", linestyle=":", linewidth=1.1, label="±1.96 SD")
    ax2.axhline(-1.96 * res_sd, color="#555555", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("log10(Frequency [Hz])", fontsize=10.2)
    ax2.set_ylabel("Residual: Actual − Predicted (dB)", fontsize=10.2)
    ax2.set_title(
        f"Residuals vs log10(Frequency)\nColored by Angle of Attack ({best_model_name})",
        fontsize=10.5,
    )
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    cbar = fig.colorbar(sc2, ax=[ax1, ax2], pad=0.02, shrink=0.92)
    cbar.set_label("Angle of Attack α (degrees)", fontsize=9.8)

    out_path = figures_dir / "13_final_residual_diagnostics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """Execute complete Step 4 evaluation, Kriging, ensembling, and interpretability workflow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_reproducibility(RANDOM_SEED)
    print_environment_versions()
    paths = resolve_paths()

    feat_cls = load_step3_feature_engineer(paths["step3_script"])
    X, y, groups = load_dataset_and_groups(paths["data_path"])
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_holdout_by_group(
        X, y, groups
    )

    _, champion_meta = load_and_verify_step3_champion(
        paths["champion_joblib"],
        paths["champion_meta"],
        X_train,
        y_train,
        groups_train,
    )

    svr_template, _, svr_cv_metrics = evaluate_svr_tuning(
        feat_cls, X_train, y_train, groups_train
    )
    gpr_template, fitted_gpr, gpr_cv_metrics, gpr_oof_preds, ard_df = evaluate_gpr_kriging(
        feat_cls, X_train, y_train, groups_train
    )

    base_templates = build_base_model_pipelines(
        feat_cls,
        champion_meta,
        paths["tuned_cv_csv"],
        svr_template,
        gpr_template,
    )

    _, fitted_models, best_model_name, best_model = run_leakage_free_ensembling(
        base_templates=base_templates,
        svr_cv_metrics=svr_cv_metrics,
        gpr_cv_metrics=gpr_cv_metrics,
        gpr_oof_preds=gpr_oof_preds,
        fitted_gpr=fitted_gpr,
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        tables_dir=paths["tables_dir"],
        models_dir=paths["models_dir"],
    )

    eval_df, preds_dict, _, _ = evaluate_holdout_test_and_calibration(
        fitted_models=fitted_models,
        best_model_name=best_model_name,
        X_test=X_test,
        y_test=y_test,
        groups_test=groups_test,
        baseline_csv=paths["baseline_csv"],
        ard_df=ard_df,
        gpr_cv_metrics=gpr_cv_metrics,
        tables_dir=paths["tables_dir"],
    )

    hgb_fitted = fitted_models["HistGradientBoosting_Tuned"]
    assert isinstance(hgb_fitted, Pipeline)
    y_pred_best = preds_dict[best_model_name]

    _, phys_imp_df, groups_df = run_interpretability_and_failure_analysis(
        best_model_name=best_model_name,
        best_model=best_model,
        hgb_pipe=hgb_fitted,
        y_pred_best=y_pred_best,
        X_test=X_test,
        y_test=y_test,
        groups_test=groups_test,
        tables_dir=paths["tables_dir"],
    )

    print("\n" + "=" * 78)
    print("7. GENERATING PUBLICATION-READY FIGURES (300 DPI)")
    print("=" * 78)
    fig10 = plot_final_model_progression(eval_df, best_model_name, paths["figures_dir"])
    fig11 = plot_gpr_uncertainty_spectra(
        groups_df=groups_df,
        X_test=X_test,
        y_test=y_test,
        groups_test=groups_test,
        best_model=best_model,
        best_model_name=best_model_name,
        fitted_gpr=fitted_gpr,
        figures_dir=paths["figures_dir"],
    )
    fig12 = plot_physical_interpretability(
        phys_imp_df=phys_imp_df,
        hgb_pipe=hgb_fitted,
        X_test=X_test,
        figures_dir=paths["figures_dir"],
    )
    fig13 = plot_final_residual_diagnostics(
        best_model_name=best_model_name,
        X_test=X_test,
        y_test=y_test,
        y_pred_best=y_pred_best,
        figures_dir=paths["figures_dir"],
    )
    print(f"Saved Figure 10 -> {fig10}")
    print(f"Saved Figure 11 -> {fig11}")
    print(f"Saved Figure 12 -> {fig12}")
    print(f"Saved Figure 13 -> {fig13}")


if __name__ == "__main__":
    main()
