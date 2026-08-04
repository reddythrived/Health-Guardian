import os
import pickle
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


RANDOM_STATE = 42
MODEL_DIR = "model"
FAST_TRAIN = os.environ.get("FAST_TRAIN", "0") == "1"

FEATURE_COLUMNS = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "cholesterol",
    "heart_rate",
    "physical_activity",
    "sleep_hours",
    "smoking",
    "alcohol_freq",
    "gender_male",
    "metabolic_load",
    "recovery_balance",
    "cardio_pressure_index",
    "stroke",
    "heart_disease_attack",
    "gen_hlth",
    "diff_walk",
    "ment_hlth",
    "phys_hlth",
    "fruits",
    "veggies",
    "any_healthcare",
    "no_doc_bc_cost",
    "income",
    "education",
]


@dataclass
class TrainedBundle:
    name: str
    model: object
    feature_columns: list
    feature_means: dict
    feature_stds: dict
    metrics: dict


def _ensure_dataframe(path: str, dataset_name: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {dataset_name} dataset at '{path}'. "
            f"Please place the CSV in the project root and rerun training."
        )
    return pd.read_csv(path)


def _fill_column(df: pd.DataFrame, col: str, fallback_series: pd.Series) -> pd.Series:
    if col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        return series.fillna(series.median())
    return fallback_series


def _drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def _clip_iqr(series: pd.Series) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or pd.isna(iqr):
        return series
    lower = q1 - (1.5 * iqr)
    upper = q3 + (1.5 * iqr)
    return series.clip(lower=lower, upper=upper)


def _sanitize_feature_ranges(df: pd.DataFrame) -> pd.DataFrame:
    bounded_ranges = {
        "age": (1, 110),
        "bmi": (10, 70),
        "glucose": (30, 450),
        "blood_pressure": (40, 250),
        "cholesterol": (80, 600),
        "heart_rate": (30, 230),
        "physical_activity": (0, 40),
        "sleep_hours": (0, 16),
        "smoking": (0, 1),
        "alcohol_freq": (0, 2),
        "gender_male": (0, 1),
        "metabolic_load": (0, 500),
        "recovery_balance": (0, 20),
        "cardio_pressure_index": (0, 500),
        "stroke": (0, 1),
        "heart_disease_attack": (0, 1),
        "gen_hlth": (1, 5),
        "diff_walk": (0, 1),
    }
    clean = df.copy()
    for col, (low, high) in bounded_ranges.items():
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
            clean[col] = clean[col].fillna(clean[col].median())
            clean[col] = clean[col].clip(low, high)
    return clean


def _prepare_common_features(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    n_rows = len(df)

    fallback = {
        "age": pd.Series(np.full(n_rows, 45.0)),
        "bmi": pd.Series(np.full(n_rows, 27.0)),
        "glucose": pd.Series(np.full(n_rows, 110.0)),
        "blood_pressure": pd.Series(np.full(n_rows, 80.0)),
        "cholesterol": pd.Series(np.full(n_rows, 200.0)),
        "heart_rate": pd.Series(np.full(n_rows, 76.0)),
        "physical_activity": pd.Series(np.full(n_rows, 4.0)),
        "sleep_hours": pd.Series(np.full(n_rows, 7.0)),
        "smoking": pd.Series(np.full(n_rows, 0.0)),
        "alcohol_freq": pd.Series(np.full(n_rows, 0.0)),
        "gender_male": pd.Series(np.full(n_rows, 0.0)),
        "stroke": pd.Series(np.full(n_rows, 0.0)),
        "heart_disease_attack": pd.Series(np.full(n_rows, 0.0)),
        "gen_hlth": pd.Series(np.full(n_rows, 3.0)),
        "diff_walk": pd.Series(np.full(n_rows, 0.0)),
        "ment_hlth": pd.Series(np.full(n_rows, 0.0)),
        "phys_hlth": pd.Series(np.full(n_rows, 0.0)),
        "fruits": pd.Series(np.full(n_rows, 1.0)),
        "veggies": pd.Series(np.full(n_rows, 1.0)),
        "any_healthcare": pd.Series(np.full(n_rows, 1.0)),
        "no_doc_bc_cost": pd.Series(np.full(n_rows, 0.0)),
        "income": pd.Series(np.full(n_rows, 5.0)),
        "education": pd.Series(np.full(n_rows, 4.0)),
    }

    prepared = pd.DataFrame()
    base_features = list(fallback.keys())

    for feature in base_features:
        source_col = mapping.get(feature)
        if source_col:
            prepared[feature] = _fill_column(df, source_col, fallback[feature])
        else:
            prepared[feature] = fallback[feature]

    # Engineered composite features
    prepared["metabolic_load"] = (
        (prepared["glucose"] * 0.45)
        + (prepared["bmi"] * 1.5)
        + (prepared["cholesterol"] * 0.2)
    )
    prepared["recovery_balance"] = (
        (prepared["sleep_hours"] * 0.9) + (prepared["physical_activity"] * 0.8)
    )
    prepared["cardio_pressure_index"] = (
        (prepared["blood_pressure"] * 0.7)
        + (prepared["heart_rate"] * 0.4)
        + (prepared["age"] * 0.25)
    )

    return _sanitize_feature_ranges(prepared)


def _prepare_native_numeric_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    numeric = df.drop(columns=[target_col], errors="ignore").copy()
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")

    # Interaction features for Heart Disease (UCI dataset)
    if "age" in numeric.columns and "thalach" in numeric.columns:
        numeric["age_hr_ratio"] = numeric["thalach"] / (numeric["age"] + 1)
    if "trestbps" in numeric.columns and "chol" in numeric.columns:
        numeric["bp_chol_prod"] = numeric["trestbps"] * numeric["chol"]
    if "oldpeak" in numeric.columns and "slope" in numeric.columns:
        numeric["st_slope_inter"] = numeric["oldpeak"] * numeric["slope"]

    for col in numeric.columns:
        numeric[col] = numeric[col].fillna(numeric[col].median())
        if numeric[col].nunique() > 10:
            numeric[col] = _clip_iqr(numeric[col])
    return numeric


def _find_best_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple:
    """Find the probability threshold that maximises F1 (better than pure accuracy for imbalanced data)."""
    thresholds = np.arange(0.05, 0.95, 0.005)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 >= best_f1:
            best_f1 = f1
            best_t = t
    return float(best_t), float(best_f1)


def _get_feature_importances(model, n_features: int) -> list:
    """Robustly extract feature importances from any model type."""
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_.tolist()
    if isinstance(model, StackingClassifier):
        # In scikit-learn StackingClassifier, estimators_ contains the list of fitted base estimators directly
        all_imps = []
        for est in model.estimators_:
            if hasattr(est, "feature_importances_"):
                all_imps.append(est.feature_importances_)
        if all_imps:
            return np.mean(all_imps, axis=0).tolist()
    if isinstance(model, VotingClassifier):
        all_imps = []
        for est in model.estimators_:
            if hasattr(est, "feature_importances_"):
                all_imps.append(est.feature_importances_)
        if all_imps:
            return np.mean(all_imps, axis=0).tolist()
    if hasattr(model, "coef_"):
        coefs = np.abs(np.ravel(model.coef_))
        total = np.sum(coefs)
        if total > 0:
            return (coefs / total).tolist()
    # Uniform fallback
    return [1.0 / n_features] * n_features


def _train_single_model(name: str, X: pd.DataFrame, y: pd.Series) -> TrainedBundle:
    print(f"\n{'='*60}")
    print(f"  Training {name} model")
    print(f"  Dataset: {len(X):,} rows | {X.shape[1]} features")
    print(f"  Class distribution: {dict(y.value_counts().sort_index())}")
    print(f"{'='*60}")

    # ── 1. Train/test split (stratified, 15% holdout) ──────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )

    # ── 2. Feature scaling ──────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_raw), columns=X.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_raw), columns=X.columns
    )

    # ── 3. SMOTE on training set only ──────────────────────────────────────
    class_counts = np.bincount(y_train)
    minority_count = class_counts.min()
    smote_k = min(5, minority_count - 1) if minority_count > 1 else 1

    if minority_count > 1:
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=smote_k)
        X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)
        print(f"  After SMOTE: {len(X_train_res):,} samples")
    else:
        X_train_res, y_train_res = X_train_scaled, y_train
        print("  Skipping SMOTE (insufficient minority samples)")

    # ── 4. Build model ─────────────────────────────────────────────────────
    if name == "Diabetes":
        if FAST_TRAIN:
            model = LGBMClassifier(
                n_estimators=200, learning_rate=0.08, num_leaves=63,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
                min_child_samples=20, subsample=0.85, colsample_bytree=0.85,
            )
        else:
            # LightGBM is superior on large tabular datasets
            lgbm = LGBMClassifier(
                n_estimators=600, learning_rate=0.04, num_leaves=127,
                max_depth=8, min_child_samples=30,
                subsample=0.85, colsample_bytree=0.85,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
            xgb = XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85,
                use_label_encoder=False, eval_metric="logloss",
                tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1,
            )
            rf = RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=5,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
            model = VotingClassifier(
                estimators=[("lgbm", lgbm), ("xgb", xgb), ("rf", rf)],
                voting="soft", n_jobs=-1,
            )

    else:  # Heart disease
        if FAST_TRAIN:
            model = RandomForestClassifier(
                n_estimators=200, max_depth=8,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        else:
            rf = RandomForestClassifier(
                n_estimators=400, max_depth=None, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
            et = ExtraTreesClassifier(
                n_estimators=400, max_depth=None, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
            xgb = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85,
                use_label_encoder=False, eval_metric="logloss",
                random_state=RANDOM_STATE, n_jobs=-1,
            )
            lgbm = LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=63,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )
            model = StackingClassifier(
                estimators=[("rf", rf), ("et", et), ("xgb", xgb), ("lgbm", lgbm)],
                final_estimator=LogisticRegression(C=1.0, max_iter=500),
                cv=5, n_jobs=-1, passthrough=False,
            )

    print(f"  Fitting model: {type(model).__name__}")
    model.fit(X_train_res, y_train_res)

    # ── 5. Evaluate on held-out test set ───────────────────────────────────
    test_probs = model.predict_proba(X_test_scaled)[:, 1]
    best_threshold, best_f1 = _find_best_threshold(test_probs, y_test)
    test_preds = (test_probs >= best_threshold).astype(int)

    final_accuracy = float(accuracy_score(y_test, test_preds))
    final_auc = float(roc_auc_score(y_test, test_probs))
    final_f1 = float(f1_score(y_test, test_preds, zero_division=0))

    metrics = {
        "final_accuracy": round(final_accuracy, 4),
        "final_auc": round(final_auc, 4),
        "final_f1": round(final_f1, 4),
        "decision_threshold": round(best_threshold, 3),
        "selected_model": type(model).__name__,
        "train_samples": int(len(X_train_res)),
        "test_samples": int(len(X_test_raw)),
    }

    print(f"\n  Results:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    return TrainedBundle(
        name=name,
        model=model,
        feature_columns=list(X.columns),
        feature_means={col: float(X[col].mean()) for col in X.columns},
        feature_stds={col: float(X[col].std() or 1.0) for col in X.columns},
        metrics=metrics,
    )


def _save_bundle(filename: str, bundle: TrainedBundle) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    output_path = os.path.join(MODEL_DIR, filename)

    feature_importances = _get_feature_importances(bundle.model, len(bundle.feature_columns))

    payload = {
        "model": bundle.model,
        "feature_columns": bundle.feature_columns,
        "feature_means": bundle.feature_means,
        "feature_stds": bundle.feature_stds,
        "feature_importances": feature_importances,
        "metrics": bundle.metrics,
    }
    with open(output_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n  [OK] Saved: {output_path}")


def train_diabetes() -> TrainedBundle:
    df = _ensure_dataframe("diabetes.csv", "diabetes")
    df = _drop_duplicates(df)
    lower_cols = {col.lower(): col for col in df.columns}

    target_col = (
        lower_cols.get("outcome")
        or lower_cols.get("diabetes_012")
        or lower_cols.get("diabetes_binary")
        or lower_cols.get("diabetes")
    )
    if not target_col:
        raise ValueError(
            "Could not find diabetes target column. Expected one of: "
            "Outcome, Diabetes_012, diabetes_binary, diabetes."
        )

    # BRFSS age bucket conversion (1–13 → approximate years)
    age_col = lower_cols.get("age")
    if age_col:
        age_values = pd.to_numeric(df[age_col], errors="coerce")
        if age_values.max() <= 13 and age_values.min() >= 1:
            age_map = {
                1: 21, 2: 25, 3: 30, 4: 35, 5: 40, 6: 45, 7: 50,
                8: 55, 9: 60, 10: 65, 11: 70, 12: 75, 13: 80,
            }
            df[age_col] = age_values.round().map(age_map).fillna(45)

    mapping = {
        "age": lower_cols.get("age"),
        "bmi": lower_cols.get("bmi"),
        "glucose": lower_cols.get("glucose"),
        "blood_pressure": lower_cols.get("bloodpressure"),
        "cholesterol": None,
        "heart_rate": None,
        "physical_activity": lower_cols.get("physactivity"),
        "sleep_hours": None,
        "smoking": lower_cols.get("smoker"),
        "alcohol_freq": lower_cols.get("hvyalcoholconsump"),
        "gender_male": lower_cols.get("sex"),
        "stroke": lower_cols.get("stroke"),
        "heart_disease_attack": lower_cols.get("heartdiseaseorattack"),
        "gen_hlth": lower_cols.get("genhlth"),
        "diff_walk": lower_cols.get("diffwalk"),
        "ment_hlth": lower_cols.get("menthlth"),
        "phys_hlth": lower_cols.get("physhlth"),
        "fruits": lower_cols.get("fruits"),
        "veggies": lower_cols.get("veggies"),
        "any_healthcare": lower_cols.get("anyhealthcare"),
        "no_doc_bc_cost": lower_cols.get("nodocbccost"),
        "income": lower_cols.get("income"),
        "education": lower_cols.get("education"),
    }

    # Derive continuous blood pressure from HighBP binary
    if not mapping["blood_pressure"] and lower_cols.get("highbp"):
        df["_derived_bp"] = np.where(
            pd.to_numeric(df[lower_cols["highbp"]], errors="coerce") > 0, 145, 110
        )
        mapping["blood_pressure"] = "_derived_bp"

    # Derive continuous cholesterol from HighChol binary
    if not mapping["cholesterol"] and lower_cols.get("highchol"):
        df["_derived_chol"] = np.where(
            pd.to_numeric(df[lower_cols["highchol"]], errors="coerce") > 0, 240, 175
        )
        mapping["cholesterol"] = "_derived_chol"

    # Derive continuous glucose from GenHlth if missing
    if not mapping["glucose"] and lower_cols.get("genhlth"):
        genhlth = pd.to_numeric(df[lower_cols["genhlth"]], errors="coerce").fillna(3)
        df["_derived_glucose"] = 80 + (genhlth * 12)
        mapping["glucose"] = "_derived_glucose"

    X = _prepare_common_features(df, mapping=mapping)
    y_raw = pd.to_numeric(df[target_col], errors="coerce").fillna(0)
    y = (y_raw > 0).astype(int)

    return _train_single_model("Diabetes", X, y)


def train_heart() -> TrainedBundle:
    df = _ensure_dataframe("heart.csv", "heart disease")
    df = _drop_duplicates(df)
    lower_cols = {col.lower(): col for col in df.columns}

    target_col = lower_cols.get("target") or lower_cols.get("num") or lower_cols.get("output")
    if not target_col:
        raise ValueError("Could not find heart disease target column (target/num/output).")

    mapping = {
        "age": lower_cols.get("age"),
        "gender_male": lower_cols.get("sex"),
        "blood_pressure": lower_cols.get("trestbps"),
        "cholesterol": lower_cols.get("chol"),
        "heart_rate": lower_cols.get("thalach"),
        "glucose": lower_cols.get("fbs"),
        "smoking": None,
        "physical_activity": None,
        "bmi": None,
    }

    # FBS is binary (1 if fasting glucose > 120). Map to representative values.
    if mapping["glucose"]:
        df["_derived_glucose"] = np.where(
            pd.to_numeric(df[mapping["glucose"]], errors="coerce") > 0, 145, 90
        )
        mapping["glucose"] = "_derived_glucose"

    X = _prepare_common_features(df, mapping=mapping)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0)
    y = (y > 0).astype(int)

    return _train_single_model("Heart disease", X, y)


if __name__ == "__main__":
    completed = []
    all_metrics = {}

    print("\n" + "="*60)
    print("  HealthGuardian — Model Training Pipeline")
    print("="*60)
    print(f"  Mode: {'FAST' if FAST_TRAIN else 'FULL (set FAST_TRAIN=1 to speed up)'}")

    try:
        diabetes_bundle = train_diabetes()
        _save_bundle("diabetes_model.pkl", diabetes_bundle)
        all_metrics["diabetes"] = diabetes_bundle.metrics
        completed.append("diabetes")
    except Exception as exc:
        import traceback
        print(f"\n[ERR] Diabetes training failed: {exc}")
        traceback.print_exc()

    try:
        heart_bundle = train_heart()
        _save_bundle("heart_model.pkl", heart_bundle)
        all_metrics["heart"] = heart_bundle.metrics
        completed.append("heart")
    except Exception as exc:
        import traceback
        print(f"\n[ERR] Heart training failed: {exc}")
        traceback.print_exc()

    if all_metrics:
        os.makedirs(MODEL_DIR, exist_ok=True)
        metrics_path = os.path.join(MODEL_DIR, "training_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\n  [OK] Saved metrics: {metrics_path}")

    print("\n" + "="*60)
    if completed:
        print(f"  [OK] Training complete: {', '.join(completed)}")
    else:
        print("  [ERR] No models trained successfully.")
    print("="*60 + "\n")
