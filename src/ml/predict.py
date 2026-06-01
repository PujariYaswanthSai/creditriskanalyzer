"""Run predictions with a saved credit risk model."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger


class PredictionService:
	"""Serve probability, explanation, and decision-rule outputs for one applicant."""

	def __init__(
		self,
		model_path: str | Path = "models/lgbm_model.joblib",
		artifacts_path: str | Path = "models/preprocessor_artifacts.joblib",
	) -> None:
		self.logger = get_logger(self.__class__.__name__)
		self.model_path = Path(model_path)
		self.artifacts_path = Path(artifacts_path)
		self.target_column = "TARGET"

		self.model = self._load_joblib(self.model_path, "LightGBM model")
		self.artifacts = self._load_joblib(self.artifacts_path, "preprocessor artifacts")

		self.binary_encoders = self.artifacts.get("binary_encoders", {})
		self.onehot_encoder = self.artifacts.get("onehot_encoder")
		self.numeric_imputer = self.artifacts.get("numeric_imputer")
		self.categorical_imputer = self.artifacts.get("categorical_imputer")

		self.model_features = self._resolve_model_features()

	def _load_joblib(self, path: Path, artifact_name: str) -> Any:
		if not path.is_file():
			raise FileNotFoundError(f"Could not find {artifact_name} at {path}")

		try:
			return joblib.load(path)
		except Exception as exc:  # pragma: no cover - defensive error context
			raise RuntimeError(f"Failed to load {artifact_name} from {path}: {exc}") from exc

	def _resolve_model_features(self) -> List[str]:
		feature_names = getattr(self.model, "feature_name_", None)
		if feature_names:
			return list(feature_names)

		booster = getattr(self.model, "booster_", None)
		if booster is not None and hasattr(booster, "feature_name"):
			return list(booster.feature_name())

		raise RuntimeError("The loaded model does not expose feature names required for prediction")

	@staticmethod
	def _normalize_raw_frame(input_dict: Dict[str, Any]) -> pd.DataFrame:
		if not input_dict:
			raise ValueError("input_dict cannot be empty")

		return pd.DataFrame([input_dict]).replace(["XNA", "XAP"], np.nan)

	def _encode_binary_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
		encoded = frame.copy()

		for column, encoder in self.binary_encoders.items():
			if column not in encoded.columns:
				encoded[column] = np.nan

			mapping = {str(label): index for index, label in enumerate(encoder.classes_)}

			def _encode_value(value: Any) -> float:
				if pd.isna(value):
					return np.nan
				return float(mapping.get(str(value), np.nan))

			encoded[column] = encoded[column].map(_encode_value).astype(float)

		return encoded

	def _encode_onehot_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
		if self.onehot_encoder is None:
			return frame.copy()

		if not hasattr(self.onehot_encoder, "feature_names_in_"):
			raise RuntimeError("Saved OneHotEncoder is missing feature metadata")

		encoded = frame.copy()
		input_columns = list(self.onehot_encoder.feature_names_in_)

		for column in input_columns:
			if column not in encoded.columns:
				encoded[column] = np.nan

		transformed = self.onehot_encoder.transform(encoded[input_columns].fillna("__missing__"))
		output_columns = list(self.onehot_encoder.get_feature_names_out(input_columns))
		onehot_frame = pd.DataFrame(transformed, columns=output_columns, index=encoded.index)

		encoded = encoded.drop(columns=input_columns).join(onehot_frame)
		return encoded

	def _apply_imputers(self, frame: pd.DataFrame) -> pd.DataFrame:
		processed = frame.copy()

		if self.numeric_imputer is not None and hasattr(self.numeric_imputer, "feature_names_in_"):
			numeric_columns = list(self.numeric_imputer.feature_names_in_)
			for column in numeric_columns:
				if column not in processed.columns:
					processed[column] = np.nan

			numeric_input = processed[numeric_columns]
			numeric_output = self.numeric_imputer.transform(numeric_input)
			numeric_frame = pd.DataFrame(numeric_output, columns=numeric_columns, index=processed.index)
		else:
			numeric_frame = processed.select_dtypes(include=["number"]).copy()

		if self.categorical_imputer is not None and hasattr(self.categorical_imputer, "feature_names_in_"):
			categorical_columns = list(self.categorical_imputer.feature_names_in_)
			for column in categorical_columns:
				if column not in processed.columns:
					processed[column] = pd.NA

			categorical_input = processed[categorical_columns]
			categorical_output = self.categorical_imputer.transform(categorical_input)
			categorical_frame = pd.DataFrame(categorical_output, columns=categorical_columns, index=processed.index)
		else:
			categorical_frame = pd.DataFrame(index=processed.index)

		combined = pd.concat([numeric_frame, categorical_frame], axis=1)
		if self.target_column in combined.columns:
			combined = combined.drop(columns=[self.target_column])

		return combined

	def _prepare_features(self, input_dict: Dict[str, Any]) -> pd.DataFrame:
		frame = self._normalize_raw_frame(input_dict)
		frame = self._encode_binary_columns(frame)
		frame = self._encode_onehot_columns(frame)
		frame = self._apply_imputers(frame)

		aligned = frame.copy()
		for feature in self.model_features:
			if feature == self.target_column:
				continue
			if feature not in aligned.columns:
				aligned[feature] = np.nan

		aligned = aligned[[feature for feature in self.model_features if feature != self.target_column]]

		return aligned

	@staticmethod
	def _band_from_probability(probability: float) -> str:
		if probability < 0.3:
			return "Low"
		if probability <= 0.6:
			return "Medium"
		return "High"

	@staticmethod
	def _score_from_probability(probability: float) -> int:
		return int(np.clip(round(probability * 100), 0, 100))

	@staticmethod
	def _humanize_feature_name(feature_name: str) -> str:
		return feature_name.replace("_", " ").strip()

	def predict(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
		"""Return the default probability, risk score, and qualitative risk band."""

		features = self._prepare_features(input_dict)
		default_probability = float(self.model.predict_proba(features)[:, 1][0])

		return {
			"default_probability": default_probability,
			"risk_score": self._score_from_probability(default_probability),
			"risk_band": self._band_from_probability(default_probability),
		}

	def explain(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
		"""Return top SHAP drivers and a base64-encoded waterfall plot."""

		features = self._prepare_features(input_dict)
		explainer = shap.TreeExplainer(self.model)
		explanation = explainer(features)
		row_explanation = explanation[0]

		shap_values = np.asarray(row_explanation.values).reshape(-1)
		feature_values = np.asarray(row_explanation.data).reshape(-1)
		feature_names = list(row_explanation.feature_names)

		ranked_indices = np.argsort(np.abs(shap_values))[::-1][:10]
		top_features: List[Dict[str, Any]] = []
		for index in ranked_indices:
			value = float(shap_values[index])
			direction = "increasing risk" if value > 0 else "decreasing risk"
			top_features.append(
				{
					"feature": feature_names[index],
					"display_name": self._humanize_feature_name(feature_names[index]),
					"shap_value": value,
					"direction": direction,
					"value": feature_values[index].item() if hasattr(feature_values[index], "item") else feature_values[index],
				}
			)

		plt.figure(figsize=(10, 6))
		shap.plots.waterfall(row_explanation, show=False)
		buffer = io.BytesIO()
		plt.gcf().savefig(buffer, format="png", bbox_inches="tight", dpi=150)
		plt.close(plt.gcf())
		waterfall_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

		return {
			"top_features": top_features,
			"shap_waterfall_base64": waterfall_base64,
		}

	def get_decision_rules(self, input_dict: Dict[str, Any]) -> List[str]:
		"""Return concise plain-English risk explanations based on the top SHAP drivers."""

		explanation = self.explain(input_dict)
		top_features = explanation["top_features"][:5]
		if len(top_features) < 3:
			raise RuntimeError("Not enough features available to generate decision rules")

		sentences: List[str] = []
		for item in top_features[:5]:
			label = item["display_name"]
			if item["direction"] == "increasing risk":
				sentences.append(f"{label} is increasing risk.")
			else:
				sentences.append(f"{label} is reducing risk.")

		return sentences[:5]


if __name__ == "__main__":
	service = PredictionService()
	print(service.predict({}))