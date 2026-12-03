"""Feature engineering, benchmarking, feature selection, and tuning for NASA Airfoil Self-Noise.

Workflow stage (strictly on X_train; X_test remains locked for Step 4):
GroupShuffleSplit (match Step 2) -> Stateless physics-informed features (Pipeline)
-> 5-fold GroupKFold ablation (Raw vs Physics) -> Inside-CV RFECV diagnostic
-> Group-aware RandomizedSearchCV tuning (Top 3 families) -> Champion export + plots.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

# Guard against OpenMP/BLAS thread oversubscription inside loky CV workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    cross_validate,
    learning_curve,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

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

STEP2_FALLBACK_BASELINES: Dict[str, Dict[str, float]] = {
    "DecisionTree_Regularized": {
        "cv_train_rmse": 3.302425,
        "cv_val_rmse": 4.119856,
        "cv_val_rmse_std": 0.342573,
    },
    "DecisionTree_Unconstrained": {
        "cv_train_rmse": 0.000000,
        "cv_val_rmse": 3.554073,
        "cv_val_rmse_std": 0.380863,
    },
    "OLS_Raw": {
        "cv_train_rmse": 4.763670,
        "cv_val_rmse": 4.813422,
        "cv_val_rmse_std": 0.313951,
    },
}


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for Python stdlib and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def resolve_paths() -> Dict[str, Path]:
    """Resolve repository paths dynamically from the script location."""
    project_root = Path(__file__).resolve().parents[1]
    figures_dir = project_root / "report" / "figures"
    tables_dir = project_root / "report" / "tables"
    models_dir = project_root / "models"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return {
        "project_root": project_root,
        "data_path": project_root / "data" / "airfoil_self_noise.dat",
        "figures_dir": figures_dir,
        "tables_dir": tables_dir,
        "models_dir": models_dir,
        "baseline_csv": tables_dir / "baseline_results.csv",
    }


def load_dataset_and_groups(
    data_path: Path,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the 1,503-row dataset with exact Step 1-2 schema and 106 config groups."""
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
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Replicate exact Step 2 GroupShuffleSplit and lock out X_test/y_test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].copy()
    groups_train = groups.iloc[train_idx].copy()
    groups_test = groups.iloc[test_idx].copy()

    assert set(groups_train).isdisjoint(set(groups_test)), (
        "Data leakage detected: train and test groups overlap!"
    )

    print("=" * 78)
    print("1. GROUP-AWARE HOLD-OUT SPLIT (STEP 2 EXACT MATCH; TEST SET LOCKED)")
    print("=" * 78)
    print(
        f"Train set : {len(X_train)} rows ({100.0 * len(X_train) / len(X):.1f}%), "
        f"{groups_train.nunique()} unique aerodynamic groups"
    )
    print(
        f"Locked set: {len(test_idx)} rows ({100.0 * len(test_idx) / len(X):.1f}%), "
        f"{groups_test.nunique()} unique groups [STRICTLY UNTOUCHED FOR STEP 4]"
    )
    print("Disjoint check: set(groups_train).isdisjoint(set(groups_test)) -> PASS")
    return X_train, y_train, groups_train


class AeroacousticFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless physics-informed transformer keeping 5 raw + 7 aeroacoustic features."""

    RAW_FEATURES: Tuple[str, ...] = tuple(FEATURE_COLUMNS)
    ENGINEERED_FEATURES: Tuple[str, ...] = (
        "log10_frequency",
        "log10_displacement_thickness",
        "strouhal_chord",
        "strouhal_thickness",
        "log10_strouhal_thickness",
        "thickness_to_chord_ratio",
        "reynolds_proxy",
    )
    ALL_FEATURES: Tuple[str, ...] = RAW_FEATURES + ENGINEERED_FEATURES

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: object = None
    ) -> "AeroacousticFeatureEngineer":
        """Record input schema metadata without learning any dataset statistics."""
        if isinstance(X, pd.DataFrame):
            missing = [col for col in self.RAW_FEATURES if col not in X.columns]
            if missing:
                raise ValueError(f"Missing required columns: {missing}")
            self.feature_names_in_ = np.asarray(self.RAW_FEATURES, dtype=object)
            self.n_features_in_ = len(self.RAW_FEATURES)
        else:
            arr = np.asarray(X)
            if arr.ndim != 2 or arr.shape[1] != len(self.RAW_FEATURES):
                raise ValueError(
                    f"Expected 2D input with {len(self.RAW_FEATURES)} features, got {arr.shape}."
                )
            self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Compute deterministic row-wise aeroacoustic features (zero cross-row state)."""
        if isinstance(X, pd.DataFrame):
            df_in = X[list(self.RAW_FEATURES)]
            index = X.index
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != len(self.RAW_FEATURES):
                raise ValueError(
                    f"Expected 2D array with {len(self.RAW_FEATURES)} columns, got {arr.shape}."
                )
            df_in = pd.DataFrame(arr, columns=list(self.RAW_FEATURES))
            index = df_in.index

        freq = df_in["frequency"].to_numpy(dtype=float)
        aoa = df_in["angle_of_attack"].to_numpy(dtype=float)
        chord = df_in["chord_length"].to_numpy(dtype=float)
        vel = df_in["free_stream_velocity"].to_numpy(dtype=float)
        delta = df_in["suction_side_displacement_thickness"].to_numpy(dtype=float)

        if np.any(freq <= 0) or np.any(delta <= 0) or np.any(chord <= 0) or np.any(vel <= 0):
            raise ValueError(
                "frequency, suction_side_displacement_thickness, chord_length, and "
                "free_stream_velocity must be strictly positive."
            )

        strouhal_chord = (freq * chord) / vel
        strouhal_thickness = (freq * delta) / vel

        return pd.DataFrame(
            {
                "frequency": freq,
                "angle_of_attack": aoa,
                "chord_length": chord,
                "free_stream_velocity": vel,
                "suction_side_displacement_thickness": delta,
                "log10_frequency": np.log10(freq),
                "log10_displacement_thickness": np.log10(delta),
                "strouhal_chord": strouhal_chord,
                "strouhal_thickness": strouhal_thickness,
                "log10_strouhal_thickness": np.log10(strouhal_thickness),
                "thickness_to_chord_ratio": delta / chord,
                "reynolds_proxy": vel * chord,
            },
            index=index,
        )

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Return ordered feature names for downstream sklearn traceability."""
        return np.asarray(self.ALL_FEATURES, dtype=object)


def get_model_specs() -> Dict[str, Dict[str, Any]]:
    """Define model family factories, tree flags, and tuning parameter spaces."""
    specs: Dict[str, Dict[str, Any]] = {
        "Poly2_Ridge": {
            "steps_fn": lambda: [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0, random_state=RANDOM_SEED)),
            ],
            "is_tree_ensemble": False,
            "supports_feature_importances": False,
            "param_distributions": {
                "poly__degree": [2, 3],
                "model__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0],
            },
        },
        "SVR_RBF": {
            "steps_fn": lambda: [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1)),
            ],
            "is_tree_ensemble": False,
            "supports_feature_importances": False,
            "param_distributions": {
                "model__C": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0],
                "model__gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.25, 0.5],
                "model__epsilon": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            },
        },
        "KNN": {
            "steps_fn": lambda: [
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=5, weights="distance")),
            ],
            "is_tree_ensemble": False,
            "supports_feature_importances": False,
            "param_distributions": {
                "model__n_neighbors": [3, 4, 5, 7, 9, 12, 15, 20],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
                "model__leaf_size": [15, 30, 50],
            },
        },
        "MLP": {
            "steps_fn": lambda: [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=1000,
                        early_stopping=True,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ],
            "is_tree_ensemble": False,
            "supports_feature_importances": False,
            "param_distributions": {
                "model__hidden_layer_sizes": [
                    (64, 32),
                    (128, 64),
                    (128, 64, 32),
                    (64, 64),
                    (100, 50),
                ],
                "model__alpha": [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5],
                "model__learning_rate_init": [5e-4, 1e-3, 3e-3, 1e-2],
                "model__activation": ["relu", "tanh"],
            },
        },
        "RandomForest": {
            "steps_fn": lambda: [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
                    ),
                )
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": True,
            "param_distributions": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [None, 12, 16, 22],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 3],
                "model__max_features": [0.6, 0.75, 0.9, 1.0],
                "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3],
            },
        },
        "ExtraTrees": {
            "steps_fn": lambda: [
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
                    ),
                )
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": True,
            "param_distributions": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [None, 14, 18, 24],
                "model__min_samples_split": [2, 3, 5],
                "model__min_samples_leaf": [1, 2, 3],
                "model__max_features": [0.75, 0.85, 1.0],
                "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3],
            },
        },
        "GradientBoosting": {
            "steps_fn": lambda: [
                ("model", GradientBoostingRegressor(random_state=RANDOM_SEED))
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": True,
            "param_distributions": {
                "model__n_estimators": [150, 250, 400, 600],
                "model__learning_rate": [0.02, 0.04, 0.06, 0.1, 0.15],
                "model__max_depth": [2, 3, 4, 5, 6],
                "model__min_samples_leaf": [1, 2, 4, 8, 15],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__max_features": ["sqrt", 0.6, 0.8, 1.0],
            },
        },
        "HistGradientBoosting": {
            "steps_fn": lambda: [
                ("model", HistGradientBoostingRegressor(random_state=RANDOM_SEED))
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": False,
            "param_distributions": {
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_iter": [200, 350, 500],
                "model__max_leaf_nodes": [15, 31, 45, 63],
                "model__max_depth": [None, 6, 8, 12],
                "model__min_samples_leaf": [5, 10, 15, 25],
                "model__l2_regularization": [0.0, 0.01, 0.1, 1.0, 3.0],
                "model__max_bins": [128, 255],
            },
        },
    }

    try:
        from xgboost import XGBRegressor

        specs["XGBoost"] = {
            "steps_fn": lambda: [
                (
                    "model",
                    XGBRegressor(
                        random_state=RANDOM_SEED, n_jobs=-1, verbosity=0
                    ),
                )
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": True,
            "param_distributions": {
                "model__n_estimators": [200, 400, 600],
                "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
                "model__max_depth": [3, 5, 7, 9],
                "model__min_child_weight": [1, 3, 5, 10],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__reg_lambda": [0.1, 1.0, 5.0, 10.0],
            },
        }
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor

        specs["LightGBM"] = {
            "steps_fn": lambda: [
                (
                    "model",
                    LGBMRegressor(
                        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1
                    ),
                )
            ],
            "is_tree_ensemble": True,
            "supports_feature_importances": True,
            "param_distributions": {
                "model__n_estimators": [200, 400, 600],
                "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
                "model__num_leaves": [15, 31, 63],
                "model__min_child_samples": [5, 10, 20, 30],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__reg_lambda": [0.0, 0.1, 1.0, 5.0],
            },
        }
    except ImportError:
        pass

    return specs


def build_pipeline(
    steps_fn: Callable[[], List[Tuple[str, Any]]],
    use_physics: bool,
) -> Pipeline:
    """Build an unfitted Pipeline with optional stateless physics feature engineering."""
    steps = list(steps_fn())
    if use_physics:
        steps = [("physics", AeroacousticFeatureEngineer())] + steps
    return Pipeline(steps)


def evaluate_pipeline_cv(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    n_splits: int = 5,
) -> Dict[str, float]:
    """Evaluate an unfitted estimator via 5-fold GroupKFold CV on X_train only."""
    cv = GroupKFold(n_splits=n_splits)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    res = cross_validate(
        estimator,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
    )
    train_rmse = max(0.0, float(-res["train_rmse"].mean()))
    val_rmses = -res["test_rmse"]
    val_rmse = float(val_rmses.mean())
    return {
        "cv_train_rmse": train_rmse,
        "cv_val_rmse": val_rmse,
        "cv_val_rmse_std": float(val_rmses.std(ddof=1)),
        "cv_val_mae": float(-res["test_mae"].mean()),
        "cv_val_r2": float(res["test_r2"].mean()),
        "overfit_gap_rmse": val_rmse - train_rmse,
    }


def run_benchmark_ablation(
    specs: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    tables_dir: Path,
) -> pd.DataFrame:
    """Benchmark all model families on Raw (5) vs Physics (12) features and export CSV."""
    print("\n" + "=" * 78)
    print("2. MULTI-FAMILY BENCHMARK & ABLATION: RAW (5) VS PHYSICS (12)")
    print("=" * 78)

    records: List[Dict[str, Any]] = []
    for model_name, spec in specs.items():
        for feature_set, use_physics in [("Raw", False), ("Physics", True)]:
            pipe = build_pipeline(spec["steps_fn"], use_physics=use_physics)
            metrics = evaluate_pipeline_cv(
                pipe, X_train, y_train, groups_train, n_splits=5
            )
            records.append(
                {
                    "model": model_name,
                    "feature_set": feature_set,
                    **metrics,
                }
            )

    benchmark_df = pd.DataFrame(records).sort_values(
        by="cv_val_rmse", ascending=True
    ).reset_index(drop=True)

    csv_path = tables_dir / "model_benchmark_cv.csv"
    benchmark_df.to_csv(csv_path, index=False, float_format="%.6f")

    pivot = benchmark_df.pivot(
        index="model", columns="feature_set", values="cv_val_rmse"
    )
    pivot["delta_physics_minus_raw"] = pivot["Physics"] - pivot["Raw"]
    pivot = pivot.sort_values(by="Physics", ascending=True)

    print("Ablation Summary (5-fold GroupKFold CV Validation RMSE in dB):")
    print(pivot.round(4).to_string())
    print(f"\nExported full benchmark table -> {csv_path}")
    return benchmark_df


def run_feature_selection_check(
    benchmark_df: pd.DataFrame,
    specs: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Dict[str, Any]:
    """Run inside-CV RFECV with GroupKFold(5) on the best Physics tree ensemble."""
    print("\n" + "=" * 78)
    print("3. LEAKAGE-FREE INSIDE-CV FEATURE SELECTION CHECK (RFECV)")
    print("=" * 78)

    tree_names = [
        name for name, spec in specs.items() if spec["is_tree_ensemble"]
    ]
    physics_trees = benchmark_df[
        (benchmark_df["feature_set"] == "Physics")
        & (benchmark_df["model"].isin(tree_names))
    ].sort_values(by="cv_val_rmse", ascending=True)

    best_tree_name = str(physics_trees.iloc[0]["model"])
    best_tree_full_rmse = float(physics_trees.iloc[0]["cv_val_rmse"])

    # Stateless transformation on X_train only (zero cross-row statistics fitted)
    engineer = AeroacousticFeatureEngineer()
    X_train_phys = engineer.fit_transform(X_train)
    feature_names = list(engineer.get_feature_names_out())

    if specs[best_tree_name]["supports_feature_importances"]:
        ranker_name = best_tree_name
    else:
        imp_trees = physics_trees[
            physics_trees["model"].map(
                lambda m: bool(specs[m]["supports_feature_importances"])
            )
        ]
        ranker_name = str(imp_trees.iloc[0]["model"])
        print(
            f"Note: Best tree ensemble '{best_tree_name}' does not expose "
            f"native feature_importances_; using top importance-supporting "
            f"tree ensemble '{ranker_name}' for RFECV ranking and verifying "
            f"both models on the selected subset."
        )

    ranker_est = clone(specs[ranker_name]["steps_fn"]()[-1][1])
    if "n_jobs" in ranker_est.get_params():
        ranker_est.set_params(n_jobs=1)  # Avoid nested loky oversubscription inside RFECV
    rfecv = RFECV(
        estimator=ranker_est,
        step=1,
        cv=GroupKFold(n_splits=5),
        scoring="neg_root_mean_squared_error",
        min_features_to_select=1,
        n_jobs=-1,
    )
    rfecv.fit(X_train_phys, y_train, groups=groups_train)

    selected_features = [
        col for col, keep in zip(feature_names, rfecv.support_) if keep
    ]
    dropped_features = [
        col for col, keep in zip(feature_names, rfecv.support_) if not keep
    ]

    mean_val_rmse_curve = -rfecv.cv_results_["mean_test_score"]
    n_features_grid = rfecv.cv_results_["n_features"]
    best_idx = int(np.argmin(mean_val_rmse_curve))
    rfecv_best_rmse = float(mean_val_rmse_curve[best_idx])
    full_12_idx = int(np.where(n_features_grid == len(feature_names))[0][0])
    ranker_full_rmse = float(mean_val_rmse_curve[full_12_idx])

    print(f"Best Physics tree ensemble : {best_tree_name} (12-feat CV Val RMSE = {best_tree_full_rmse:.4f} dB)")
    print(f"RFECV ranker estimator     : {ranker_name} (12-feat RFECV RMSE = {ranker_full_rmse:.4f} dB)")
    print(f"Optimal subset size (k)    : {int(rfecv.n_features_)} / {len(feature_names)} features")
    print(f"Selected features          : {selected_features}")
    print(f"Pruned features            : {dropped_features if dropped_features else 'None (all 12 retained)'}")
    print(f"RFECV best subset CV RMSE  : {rfecv_best_rmse:.4f} dB (delta vs 12-feat: {rfecv_best_rmse - ranker_full_rmse:+.4f} dB)")

    best_tree_subset_rmse = rfecv_best_rmse
    if ranker_name != best_tree_name:
        best_est = specs[best_tree_name]["steps_fn"]()[-1][1]
        subset_metrics = evaluate_pipeline_cv(
            clone(best_est),
            X_train_phys[selected_features],
            y_train,
            groups_train,
            n_splits=5,
        )
        best_tree_subset_rmse = subset_metrics["cv_val_rmse"]
        print(
            f"{best_tree_name} on RFECV subset ({len(selected_features)} feats): "
            f"{best_tree_subset_rmse:.4f} dB (delta vs 12-feat: {best_tree_subset_rmse - best_tree_full_rmse:+.4f} dB)"
        )

    return {
        "best_tree_name": best_tree_name,
        "ranker_name": ranker_name,
        "n_selected": int(rfecv.n_features_),
        "selected_features": selected_features,
        "dropped_features": dropped_features,
        "rfecv_best_rmse": rfecv_best_rmse,
        "best_tree_full_rmse": best_tree_full_rmse,
        "best_tree_subset_rmse": best_tree_subset_rmse,
    }


def _to_json_safe(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numpy scalar parameter values into standard Python JSON types."""
    clean: Dict[str, Any] = {}
    for key, val in params.items():
        if isinstance(val, np.generic):
            clean[key] = val.item()
        elif isinstance(val, tuple):
            clean[key] = list(val)
        else:
            clean[key] = val
    return clean


def tune_top_models_and_save_champion(
    benchmark_df: pd.DataFrame,
    specs: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    tables_dir: Path,
    models_dir: Path,
) -> Tuple[pd.DataFrame, Pipeline, Dict[str, Any]]:
    """Tune top 3 distinct model families via GroupKFold RandomizedSearchCV and save champion."""
    print("\n" + "=" * 78)
    print("4. GROUP-AWARE HYPERPARAMETER TUNING (TOP 3 DISTINCT FAMILIES)")
    print("=" * 78)

    best_per_family = (
        benchmark_df.sort_values(by="cv_val_rmse", ascending=True)
        .drop_duplicates(subset=["model"], keep="first")
        .head(3)
        .reset_index(drop=True)
    )

    tuned_records: List[Dict[str, Any]] = []
    tuned_estimators: Dict[str, Pipeline] = {}
    tuned_metadata_map: Dict[str, Dict[str, Any]] = {}

    for _, row in best_per_family.iterrows():
        family = str(row["model"])
        feature_set = str(row["feature_set"])
        untuned_rmse = float(row["cv_val_rmse"])
        use_physics = feature_set == "Physics"

        base_pipe = build_pipeline(specs[family]["steps_fn"], use_physics=use_physics)
        if "model__n_jobs" in base_pipe.get_params():
            # Prevent nested n_jobs=-1 thread oversubscription inside RandomizedSearchCV
            base_pipe.set_params(model__n_jobs=1)
        param_dist = specs[family]["param_distributions"]

        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_dist,
            n_iter=25,
            cv=GroupKFold(n_splits=5),
            scoring="neg_root_mean_squared_error",
            refit=True,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        search.fit(X_train, y_train, groups=groups_train)

        best_pipe = clone(search.best_estimator_)
        cv_metrics = evaluate_pipeline_cv(
            best_pipe, X_train, y_train, groups_train, n_splits=5
        )
        best_params = _to_json_safe(search.best_params_)
        display_name = f"{family}_Tuned"

        tuned_estimators[display_name] = best_pipe
        tuned_metadata_map[display_name] = {
            "family": family,
            "feature_set": feature_set,
            "best_params": best_params,
            "untuned_cv_val_rmse": untuned_rmse,
            "cv_metrics": cv_metrics,
        }

        tuned_records.append(
            {
                "model": display_name,
                "family": family,
                "feature_set": feature_set,
                "untuned_cv_val_rmse": untuned_rmse,
                **cv_metrics,
                "best_params": json.dumps(best_params, sort_keys=True),
            }
        )
        print(
            f"{display_name:24s} [{feature_set:7s}] | "
            f"Untuned Val={untuned_rmse:.4f} -> Tuned Val={cv_metrics['cv_val_rmse']:.4f} "
            f"(±{cv_metrics['cv_val_rmse_std']:.4f}) dB | "
            f"Train={cv_metrics['cv_train_rmse']:.4f} dB | Gap={cv_metrics['overfit_gap_rmse']:.4f} dB"
        )

    tuned_df = (
        pd.DataFrame(tuned_records)
        .sort_values(by="cv_val_rmse", ascending=True)
        .reset_index(drop=True)
    )
    tuned_csv_path = tables_dir / "tuned_models_cv.csv"
    tuned_df.to_csv(tuned_csv_path, index=False, float_format="%.6f")
    print(f"\nExported tuned CV table -> {tuned_csv_path}")

    champion_name = str(tuned_df.iloc[0]["model"])
    champion_info = tuned_metadata_map[champion_name]
    champion_pipeline = clone(tuned_estimators[champion_name]).fit(X_train, y_train)

    joblib_path = models_dir / "champion_pipeline.joblib"
    joblib.dump(champion_pipeline, joblib_path)

    feature_names_out = (
        list(AeroacousticFeatureEngineer.ALL_FEATURES)
        if champion_info["feature_set"] == "Physics"
        else list(FEATURE_COLUMNS)
    )
    metadata_payload = {
        "champion_model": champion_name,
        "family": champion_info["family"],
        "feature_set": champion_info["feature_set"],
        "n_input_features": len(FEATURE_COLUMNS),
        "input_features": FEATURE_COLUMNS,
        "pipeline_feature_names": feature_names_out,
        "cv_protocol": "GroupKFold(n_splits=5) on X_train only (hold-out X_test locked)",
        "n_train_rows": int(len(X_train)),
        "n_train_groups": int(groups_train.nunique()),
        "untuned_cv_val_rmse": champion_info["untuned_cv_val_rmse"],
        "cv_metrics": champion_info["cv_metrics"],
        "best_params": champion_info["best_params"],
        "random_seed": RANDOM_SEED,
    }
    meta_path = models_dir / "champion_metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata_payload, fh, indent=2)

    print(f"Champion pipeline ({champion_name}) saved -> {joblib_path}")
    print(f"Champion metadata saved                   -> {meta_path}")
    return tuned_df, champion_pipeline, metadata_payload


def load_step2_reference_metrics(baseline_csv: Path) -> Dict[str, Dict[str, float]]:
    """Read exact Step 2 CV metrics from baseline_results.csv with fallback."""
    refs = {k: dict(v) for k, v in STEP2_FALLBACK_BASELINES.items()}
    if not baseline_csv.exists():
        return refs
    df = pd.read_csv(baseline_csv)
    for model_name in refs:
        row = df[df["model"] == model_name]
        if not row.empty:
            r = row.iloc[0]
            refs[model_name] = {
                "cv_train_rmse": float(r["cv_train_rmse"]),
                "cv_val_rmse": float(r["cv_val_rmse"]),
                "cv_val_rmse_std": float(r["cv_val_rmse_std"]),
            }
    return refs


def plot_raw_vs_physics_comparison(
    benchmark_df: pd.DataFrame,
    step2_refs: Dict[str, Dict[str, float]],
    figures_dir: Path,
) -> Path:
    """Save 07_model_comparison_raw_vs_physics.png comparing Raw vs Physics CV RMSE."""
    phys_order = (
        benchmark_df[benchmark_df["feature_set"] == "Physics"]
        .sort_values(by="cv_val_rmse", ascending=False)
        ["model"]
        .tolist()
    )
    raw_df = (
        benchmark_df[benchmark_df["feature_set"] == "Raw"]
        .set_index("model")
        .loc[phys_order]
    )
    phys_df = (
        benchmark_df[benchmark_df["feature_set"] == "Physics"]
        .set_index("model")
        .loc[phys_order]
    )

    y_pos = np.arange(len(phys_order))
    bar_h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    ax.barh(
        y_pos - bar_h / 2,
        raw_df["cv_val_rmse"],
        xerr=raw_df["cv_val_rmse_std"],
        height=bar_h,
        label="Raw Features (5 inputs)",
        color="#7b9bb8",
        edgecolor="white",
        capsize=3,
        error_kw={"ecolor": "#333333", "elinewidth": 1.0},
    )
    ax.barh(
        y_pos + bar_h / 2,
        phys_df["cv_val_rmse"],
        xerr=phys_df["cv_val_rmse_std"],
        height=bar_h,
        label="Physics-Engineered Features (12 inputs)",
        color="#1f6f8b",
        edgecolor="white",
        capsize=3,
        error_kw={"ecolor": "#111111", "elinewidth": 1.0},
    )

    for idx, model_name in enumerate(phys_order):
        r_val = float(raw_df.loc[model_name, "cv_val_rmse"])
        r_sd = float(raw_df.loc[model_name, "cv_val_rmse_std"])
        p_val = float(phys_df.loc[model_name, "cv_val_rmse"])
        p_sd = float(phys_df.loc[model_name, "cv_val_rmse_std"])
        ax.text(
            r_val + r_sd + 0.08,
            idx - bar_h / 2,
            f"{r_val:.2f} (±{r_sd:.2f})",
            va="center",
            fontsize=8.2,
            color="#35516b",
        )
        ax.text(
            p_val + p_sd + 0.08,
            idx + bar_h / 2,
            f"{p_val:.2f} (±{p_sd:.2f})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0f4c5c",
        )

    dt_reg_rmse = step2_refs["DecisionTree_Regularized"]["cv_val_rmse"]
    ols_raw_rmse = step2_refs["OLS_Raw"]["cv_val_rmse"]
    ax.axvline(
        dt_reg_rmse,
        color="#d95f02",
        linestyle="--",
        linewidth=1.5,
        label=f"Step 2 Best Regularized Baseline (DecisionTree_Reg: {dt_reg_rmse:.2f} dB)",
    )
    ax.axvline(
        ols_raw_rmse,
        color="#7570b3",
        linestyle=":",
        linewidth=1.7,
        label=f"Step 2 Linear Baseline (OLS_Raw: {ols_raw_rmse:.2f} dB)",
    )

    max_x = float(
        (benchmark_df["cv_val_rmse"] + benchmark_df["cv_val_rmse_std"]).max()
    )
    ax.set_xlim(0, max(max_x, ols_raw_rmse) + 1.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(phys_order, fontsize=9.5)
    ax.set_xlabel("5-Fold GroupKFold CV Validation RMSE (dB)", fontsize=10.5)
    ax.set_title(
        "Ablation Benchmark: Raw (5) vs Physics-Engineered (12) Features (GroupKFold CV)",
        fontsize=12,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=0.95)
    fig.tight_layout()

    out_path = figures_dir / "07_model_comparison_raw_vs_physics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_tuned_bias_variance(
    tuned_df: pd.DataFrame,
    step2_refs: Dict[str, Dict[str, float]],
    figures_dir: Path,
) -> Path:
    """Save 08_tuned_models_bias_variance.png showing Train vs Val RMSE progress."""
    rows: List[Dict[str, Any]] = [
        {
            "label": "[Step 2] OLS_Raw (Linear Baseline)",
            "cv_train_rmse": step2_refs["OLS_Raw"]["cv_train_rmse"],
            "cv_val_rmse": step2_refs["OLS_Raw"]["cv_val_rmse"],
            "cv_val_rmse_std": step2_refs["OLS_Raw"]["cv_val_rmse_std"],
            "is_step2": True,
        },
        {
            "label": "[Step 2] DecisionTree_Unconstrained",
            "cv_train_rmse": step2_refs["DecisionTree_Unconstrained"]["cv_train_rmse"],
            "cv_val_rmse": step2_refs["DecisionTree_Unconstrained"]["cv_val_rmse"],
            "cv_val_rmse_std": step2_refs["DecisionTree_Unconstrained"]["cv_val_rmse_std"],
            "is_step2": True,
        },
    ]

    # Append tuned top 3 in reverse rank order so #1 champion sits at top of chart
    for _, r in tuned_df.iloc[::-1].iterrows():
        rows.append(
            {
                "label": f"[Step 3] {r['model']} ({r['feature_set']})",
                "cv_train_rmse": float(r["cv_train_rmse"]),
                "cv_val_rmse": float(r["cv_val_rmse"]),
                "cv_val_rmse_std": float(r["cv_val_rmse_std"]),
                "is_step2": False,
            }
        )

    plot_df = pd.DataFrame(rows)
    y_pos = np.arange(len(plot_df))
    bar_h = 0.36

    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    ax.barh(
        y_pos + bar_h / 2,
        plot_df["cv_train_rmse"],
        height=bar_h,
        label="CV Train RMSE",
        color="#4c78a8",
        edgecolor="white",
    )
    ax.barh(
        y_pos - bar_h / 2,
        plot_df["cv_val_rmse"],
        xerr=plot_df["cv_val_rmse_std"],
        height=bar_h,
        label="CV Validation RMSE (±1 SD)",
        color="#e45756",
        edgecolor="white",
        capsize=4,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2},
    )

    for idx, r in plot_df.iterrows():
        gap = float(r["cv_val_rmse"] - r["cv_train_rmse"])
        ax.text(
            float(r["cv_train_rmse"]) + 0.08,
            idx + bar_h / 2,
            f"{r['cv_train_rmse']:.2f} (gap {gap:+.2f})",
            va="center",
            fontsize=8.3,
            color="#2c4a6e",
        )
        ax.text(
            float(r["cv_val_rmse"]) + float(r["cv_val_rmse_std"]) + 0.08,
            idx - bar_h / 2,
            f"{r['cv_val_rmse']:.2f} (±{r['cv_val_rmse_std']:.2f})",
            va="center",
            fontsize=8.5,
            fontweight="bold" if not r["is_step2"] else "normal",
            color="#9e2a2b",
        )

    ax.axhline(1.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    max_x = float((plot_df["cv_val_rmse"] + plot_df["cv_val_rmse_std"]).max())
    ax.set_xlim(0, max_x + 1.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["label"], fontsize=9.3)
    ax.set_xlabel("Root Mean Squared Error — RMSE (dB)", fontsize=10.5)
    ax.set_title(
        "Bias-Variance Progression: Step 2 Baselines vs Top 3 Tuned Step 3 Models",
        fontsize=12,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = figures_dir / "08_tuned_models_bias_variance.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_champion_learning_curve(
    champion_pipeline: Pipeline,
    champion_meta: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    figures_dir: Path,
) -> Path:
    """Save 09_learning_curve_champion.png using GroupKFold(5) learning_curve."""
    # shuffle=True prevents sequential airfoil-block ordering bias within each CV fold
    # while GroupKFold(5) keeps validation aerodynamic groups strictly disjoint.
    lc_estimator = clone(champion_pipeline)
    if "model__n_jobs" in lc_estimator.get_params():
        lc_estimator.set_params(model__n_jobs=1)
    train_sizes, train_scores, val_scores = learning_curve(
        estimator=lc_estimator,
        X=X_train,
        y=y_train,
        groups=groups_train,
        cv=GroupKFold(n_splits=5),
        train_sizes=np.linspace(0.15, 1.0, 8),
        scoring="neg_root_mean_squared_error",
        shuffle=True,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    train_rmse = np.maximum(0.0, -train_scores)
    val_rmse = -val_scores
    train_mean = train_rmse.mean(axis=1)
    train_std = train_rmse.std(axis=1, ddof=1)
    val_mean = val_rmse.mean(axis=1)
    val_std = val_rmse.std(axis=1, ddof=1)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.plot(
        train_sizes,
        train_mean,
        marker="o",
        linewidth=2.0,
        color="#4c78a8",
        label="CV Train RMSE",
    )
    ax.fill_between(
        train_sizes,
        np.maximum(0.0, train_mean - train_std),
        train_mean + train_std,
        color="#4c78a8",
        alpha=0.18,
    )

    ax.plot(
        train_sizes,
        val_mean,
        marker="s",
        linewidth=2.2,
        color="#e45756",
        label="CV Validation RMSE (±1 SD)",
    )
    ax.fill_between(
        train_sizes,
        np.maximum(0.0, val_mean - val_std),
        val_mean + val_std,
        color="#e45756",
        alpha=0.18,
    )

    ax.annotate(
        f"Final Val: {val_mean[-1]:.2f} ± {val_std[-1]:.2f} dB\n"
        f"Final Train: {train_mean[-1]:.2f} dB",
        xy=(train_sizes[-1], val_mean[-1]),
        xytext=(train_sizes[-3], val_mean[-1] + 0.9),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.1},
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc"},
    )

    ax.set_xlabel("Training Fold Sample Size (rows)", fontsize=10.5)
    ax.set_ylabel("Root Mean Squared Error — RMSE (dB)", fontsize=10.5)
    ax.set_title(
        f"Group-Aware Learning Curve: {champion_meta['champion_model']} "
        f"({champion_meta['feature_set']} Features, GroupKFold-5)",
        fontsize=11.8,
        pad=12,
    )
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = figures_dir / "09_learning_curve_champion.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    """Execute full Step 3 feature engineering, benchmarking, selection, and tuning workflow."""
    set_reproducibility(RANDOM_SEED)
    paths = resolve_paths()

    X, y, groups = load_dataset_and_groups(paths["data_path"])
    X_train, y_train, groups_train = split_holdout_by_group(X, y, groups)

    specs = get_model_specs()
    benchmark_df = run_benchmark_ablation(
        specs, X_train, y_train, groups_train, paths["tables_dir"]
    )
    _ = run_feature_selection_check(
        benchmark_df, specs, X_train, y_train, groups_train
    )
    tuned_df, champion_pipeline, champion_meta = tune_top_models_and_save_champion(
        benchmark_df,
        specs,
        X_train,
        y_train,
        groups_train,
        paths["tables_dir"],
        paths["models_dir"],
    )

    print("\n" + "=" * 78)
    print("5. GENERATING PUBLICATION-READY FIGURES (300 DPI)")
    print("=" * 78)
    step2_refs = load_step2_reference_metrics(paths["baseline_csv"])
    fig7 = plot_raw_vs_physics_comparison(
        benchmark_df, step2_refs, paths["figures_dir"]
    )
    fig8 = plot_tuned_bias_variance(
        tuned_df, step2_refs, paths["figures_dir"]
    )
    fig9 = plot_champion_learning_curve(
        champion_pipeline,
        champion_meta,
        X_train,
        y_train,
        groups_train,
        paths["figures_dir"],
    )
    print(f"Saved Figure 07 -> {fig7}")
    print(f"Saved Figure 08 -> {fig8}")
    print(f"Saved Figure 09 -> {fig9}")


if __name__ == "__main__":
    main()
