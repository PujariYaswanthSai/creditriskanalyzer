"""Evaluate model performance on held-out credit risk data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
	auc,
	average_precision_score,
	confusion_matrix,
	f1_score,
	precision_recall_curve,
	precision_score,
	recall_score,
	roc_auc_score,
	roc_curve,
)


def _get_score_vector(model: Any, X_test: pd.DataFrame) -> np.ndarray:
	"""Return a continuous score vector for ranking metrics and curves."""

	if hasattr(model, "predict_proba"):
		return model.predict_proba(X_test)[:, 1]
	if hasattr(model, "decision_function"):
		return model.decision_function(X_test)
	return model.predict(X_test)


def evaluate(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
	"""Evaluate a fitted model and save ROC / Precision-Recall curves."""

	plots_dir = Path("models") / "plots"
	plots_dir.mkdir(parents=True, exist_ok=True)

	y_score = _get_score_vector(model, X_test)
	y_pred = (y_score >= 0.5).astype(int)

	roc_auc = roc_auc_score(y_test, y_score)
	precision, recall, _ = precision_recall_curve(y_test, y_score)
	pr_auc = average_precision_score(y_test, y_score)
	precision_value = precision_score(y_test, y_pred, zero_division=0)
	recall_value = recall_score(y_test, y_pred, zero_division=0)
	f1_value = f1_score(y_test, y_pred, zero_division=0)
	cm = confusion_matrix(y_test, y_pred)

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
	fig.savefig(plots_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
	plt.close(fig)

	fig, ax = plt.subplots(figsize=(8, 6))
	ax.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
	ax.set_xlabel("Recall")
	ax.set_ylabel("Precision")
	ax.set_title("Precision-Recall Curve")
	ax.legend(loc="lower left")
	fig.tight_layout()
	fig.savefig(plots_dir / "pr_curve.png", dpi=150, bbox_inches="tight")
	plt.close(fig)

	return {
		"roc_auc": roc_auc,
		"pr_auc": pr_auc,
		"precision": precision_value,
		"recall": recall_value,
		"f1": f1_value,
		"confusion_matrix": cm,
	}