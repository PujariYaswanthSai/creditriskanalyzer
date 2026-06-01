"""Train the credit risk model and save the fitted artifact."""

from __future__ import annotations

from pathlib import Path
from pprint import pformat
import json

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.loader import DataLoader
from src.data.preprocessor import Preprocessor
from src.ml.evaluate import evaluate
from src.utils.logger import get_logger


def _log_metrics(logger, model_name: str, y_test: pd.Series, y_score, y_pred) -> None:
	"""Print and log the core evaluation outputs."""

	roc_auc = roc_auc_score(y_test, y_score)
	pr_auc = average_precision_score(y_test, y_score)
	report = classification_report(y_test, y_pred, zero_division=0)

	logger.info("%s ROC-AUC: %.4f", model_name, roc_auc)
	logger.info("%s PR-AUC: %.4f", model_name, pr_auc)
	logger.info("%s classification report:\n%s", model_name, report)

	print(f"{model_name} ROC-AUC: {roc_auc:.4f}")
	print(f"{model_name} PR-AUC: {pr_auc:.4f}")
	print(f"{model_name} classification report:\n{report}")


def train() -> dict:
	"""Run the end-to-end training pipeline."""

	logger = get_logger(__name__)
	model_dir = Path("models")
	model_dir.mkdir(parents=True, exist_ok=True)

	loader = DataLoader()
	merged_data = loader.load_and_merge()

	preprocessor = Preprocessor(merged_data, model_dir=model_dir)
	features, target = preprocessor.fit_transform(merged_data)

	X_train, X_test, y_train, y_test = train_test_split(
		features,
		target,
		test_size=0.2,
		random_state=42,
		stratify=target,
	)

	smote = SMOTE(random_state=42)
	X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

	lgbm_model = LGBMClassifier(
		n_estimators=500,
		learning_rate=0.05,
		num_leaves=31,
		class_weight="balanced",
		random_state=42,
	)
	lgbm_model.fit(X_train_resampled, y_train_resampled)

	logistic_model = LogisticRegression(
		max_iter=1000,
		class_weight="balanced",
		random_state=42,
		n_jobs=None,
	)
	logistic_model.fit(X_train_resampled, y_train_resampled)

	lgbm_y_score = lgbm_model.predict_proba(X_test)[:, 1]
	lgbm_y_pred = (lgbm_y_score >= 0.5).astype(int)
	_log_metrics(logger, "LightGBM", y_test, lgbm_y_score, lgbm_y_pred)

	logistic_y_score = logistic_model.predict_proba(X_test)[:, 1]
	logistic_y_pred = (logistic_y_score >= 0.5).astype(int)
	_log_metrics(logger, "LogisticRegression", y_test, logistic_y_score, logistic_y_pred)

	lgbm_eval = evaluate(lgbm_model, X_test, y_test)
	logger.info("LightGBM evaluation summary: %s", pformat(lgbm_eval))

	metrics_payload = {
		"roc_auc": float(lgbm_eval["roc_auc"]),
		"pr_auc": float(lgbm_eval["pr_auc"]),
		"precision": float(lgbm_eval["precision"]),
		"recall": float(lgbm_eval["recall"]),
		"f1": float(lgbm_eval["f1"]),
		"confusion_matrix": lgbm_eval["confusion_matrix"].tolist(),
	}
	with open(model_dir / "metrics.json", "w", encoding="utf-8") as metrics_file:
		json.dump(metrics_payload, metrics_file, indent=2)

	feature_importance = pd.DataFrame(
		{
			"feature": X_train.columns,
			"importance": lgbm_model.feature_importances_,
		}
	).sort_values("importance", ascending=False)

	feature_importance.to_csv(model_dir / "feature_importance.csv", index=False)
	joblib.dump(lgbm_model, model_dir / "lgbm_model.joblib")

	top_10_features = feature_importance.head(10)
	logger.info("Top 10 most important features:\n%s", top_10_features.to_string(index=False))
	print("Top 10 most important features:")
	print(top_10_features.to_string(index=False))

	return {
		"lgbm_model": lgbm_model,
		"logistic_model": logistic_model,
		"feature_importance": feature_importance,
		"metrics": lgbm_eval,
		"X_test": X_test,
		"y_test": y_test,
	}


if __name__ == "__main__":
	train()