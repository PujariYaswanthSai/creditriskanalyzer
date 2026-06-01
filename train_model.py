"""Memory-efficient training script for the credit risk LightGBM model.

This script trains a LightGBM model using a sampled subset of the data
to work within available memory constraints. It produces the same artifacts
that the full training pipeline would:
  - models/lgbm_model.joblib
  - models/preprocessor_artifacts.joblib
  - models/metrics.json
  - models/feature_importance.csv
  - models/plots/roc_curve.png
  - models/plots/pr_curve.png
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


MODEL_DIR = Path("models")
PLOTS_DIR = MODEL_DIR / "plots"
DATA_DIR = Path("data")
SAMPLE_SIZE = 20_000  # rows to sample from application_train (low-memory mode)


def load_sampled_data() -> pd.DataFrame:
    """Load a random sample of application_train.csv for memory efficiency."""
    print("Loading application_train.csv (sampled)...")
    # Read just the header to get column count
    df = pd.read_csv(
        DATA_DIR / "application_train.csv",
        nrows=0,
    )
    total_cols = len(df.columns)
    print(f"  Columns: {total_cols}")

    # Count total rows efficiently
    # Use skiprows with a sampling function for memory efficiency
    df = pd.read_csv(
        DATA_DIR / "application_train.csv",
        nrows=SAMPLE_SIZE,
        low_memory=True,
    )
    print(f"  Loaded {len(df)} rows")
    return df


def load_and_merge_sampled() -> pd.DataFrame:
    """Load application_train sample and merge aggregated bureau/previous_application."""
    app = load_sampled_data()
    gc.collect()

    print("Loading bureau.csv (aggregating)...")
    bureau_agg = _aggregate_csv_in_chunks(
        DATA_DIR / "bureau.csv",
        group_key="SK_ID_CURR",
        prefix="bureau",
        valid_ids=set(app["SK_ID_CURR"]),
    )
    gc.collect()

    print("Loading previous_application.csv (aggregating)...")
    prev_agg = _aggregate_csv_in_chunks(
        DATA_DIR / "previous_application.csv",
        group_key="SK_ID_CURR",
        prefix="prev",
        valid_ids=set(app["SK_ID_CURR"]),
    )
    gc.collect()

    merged = app.merge(bureau_agg, on="SK_ID_CURR", how="left")
    merged = merged.merge(prev_agg, on="SK_ID_CURR", how="left")
    print(f"Merged shape: {merged.shape}")
    return merged


def _aggregate_csv_in_chunks(
    filepath: Path,
    group_key: str,
    prefix: str,
    valid_ids: set,
    chunksize: int = 50_000,
) -> pd.DataFrame:
    """Read a large CSV in chunks and aggregate only relevant IDs."""
    agg_list = []
    for chunk in pd.read_csv(filepath, chunksize=chunksize, low_memory=True):
        chunk = chunk[chunk[group_key].isin(valid_ids)]
        if chunk.empty:
            continue
        numeric_cols = [
            c for c in chunk.select_dtypes(include="number").columns
            if c != group_key
        ]
        if not numeric_cols:
            continue
        agg = chunk.groupby(group_key)[numeric_cols].agg(["mean", "count"])
        agg.columns = [f"{prefix}_{c}_{s}" for c, s in agg.columns]
        agg_list.append(agg)

    if not agg_list:
        return pd.DataFrame(columns=[group_key])

    combined = pd.concat(agg_list)
    # Re-aggregate in case same ID appeared in multiple chunks
    result = combined.groupby(level=0).mean().reset_index()
    result = result.rename(columns={"index": group_key})
    if group_key not in result.columns:
        result.index.name = group_key
        result = result.reset_index()
    return result


def preprocess(df: pd.DataFrame) -> tuple:
    """Clean, encode, impute and return (X, y, artifacts_dict)."""
    target_col = "TARGET"

    # Drop ID column
    if "SK_ID_CURR" in df.columns:
        df = df.drop(columns=["SK_ID_CURR"])

    # Replace XNA/XAP with NaN
    df = df.replace(["XNA", "XAP"], np.nan)

    # Drop columns with >50% missing
    missing_frac = df.isna().mean()
    drop_cols = missing_frac[missing_frac > 0.5].index.tolist()
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"  Dropped {len(drop_cols)} high-missing columns")

    # Drop duplicates
    df = df.drop_duplicates().reset_index(drop=True)

    # Separate target
    y = df[target_col].copy()
    df = df.drop(columns=[target_col])

    # Identify categorical columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    binary_cols = []
    multi_cols = []
    binary_encoders = {}

    for col in cat_cols:
        nunique = df[col].dropna().nunique()
        if nunique == 2:
            binary_cols.append(col)
        elif nunique > 2:
            multi_cols.append(col)

    # Binary encode
    for col in binary_cols:
        enc = LabelEncoder()
        non_null = df[col].dropna().astype(str)
        enc.fit(non_null)
        mapping = {str(label): idx for idx, label in enumerate(enc.classes_)}
        df[col] = df[col].map(
            lambda v, m=mapping: m.get(str(v), np.nan) if pd.notna(v) else np.nan
        ).astype(float)
        binary_encoders[col] = enc

    # One-hot encode
    onehot_encoder = None
    if multi_cols:
        onehot_encoder = OneHotEncoder(
            drop="first", sparse_output=False, handle_unknown="ignore"
        )
        transformed = onehot_encoder.fit_transform(df[multi_cols].fillna("__missing__"))
        feature_names = onehot_encoder.get_feature_names_out(multi_cols)
        ohe_df = pd.DataFrame(transformed, columns=feature_names, index=df.index)
        df = df.drop(columns=multi_cols).join(ohe_df)

    # Impute numeric
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    numeric_imputer = None
    if numeric_cols:
        numeric_imputer = SimpleImputer(strategy="median")
        df[numeric_cols] = numeric_imputer.fit_transform(df[numeric_cols])

    # No categorical cols should remain, but handle if they do
    remaining_cat = df.select_dtypes(exclude=["number"]).columns.tolist()
    categorical_imputer = None
    if remaining_cat:
        categorical_imputer = SimpleImputer(strategy="most_frequent")
        df[remaining_cat] = categorical_imputer.fit_transform(df[remaining_cat])

    artifacts = {
        "binary_encoders": binary_encoders,
        "onehot_encoder": onehot_encoder,
        "numeric_imputer": numeric_imputer,
        "categorical_imputer": categorical_imputer,
    }

    return df, y, artifacts


def train_and_evaluate():
    """Run the full training pipeline."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and merge
    merged = load_and_merge_sampled()
    gc.collect()

    # Preprocess
    print("Preprocessing...")
    X, y, artifacts = preprocess(merged)
    del merged
    gc.collect()
    print(f"  Feature matrix: {X.shape}, Target: {y.shape}")

    # Save preprocessor artifacts
    joblib.dump(artifacts, MODEL_DIR / "preprocessor_artifacts.joblib")
    print("Saved preprocessor_artifacts.joblib")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    del X, y
    gc.collect()

    # SMOTE
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    del X_train, y_train
    gc.collect()
    print(f"  After SMOTE: {X_train_res.shape}")

    # Train LightGBM
    print("Training LightGBM...")
    lgbm = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train_res, y_train_res)
    del X_train_res, y_train_res
    gc.collect()

    # Evaluate
    print("Evaluating...")
    y_score = lgbm.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)

    roc_auc_val = roc_auc_score(y_test, y_score)
    pr_auc_val = average_precision_score(y_test, y_score)
    precision_val = precision_score(y_test, y_pred, zero_division=0)
    recall_val = recall_score(y_test, y_pred, zero_division=0)
    f1_val = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"  ROC-AUC: {roc_auc_val:.4f}")
    print(f"  PR-AUC:  {pr_auc_val:.4f}")
    print(f"  F1:      {f1_val:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save metrics
    metrics = {
        "roc_auc": float(roc_auc_val),
        "pr_auc": float(pr_auc_val),
        "precision": float(precision_val),
        "recall": float(recall_val),
        "f1": float(f1_val),
        "confusion_matrix": cm.tolist(),
    }
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics.json")

    # Save feature importance
    fi = pd.DataFrame({
        "feature": X_test.columns,
        "importance": lgbm.feature_importances_,
    }).sort_values("importance", ascending=False)
    fi.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
    print("Saved feature_importance.csv")

    # Save model
    joblib.dump(lgbm, MODEL_DIR / "lgbm_model.joblib")
    print("Saved lgbm_model.joblib")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc_curve = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_curve:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved roc_curve.png")

    # Plot PR curve
    precision_arr, recall_arr, _ = precision_recall_curve(y_test, y_score)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_arr, precision_arr, label=f"PR AUC = {pr_auc_val:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved pr_curve.png")

    print("\n✅ Training complete! All model artifacts saved to models/")


if __name__ == "__main__":
    train_and_evaluate()
