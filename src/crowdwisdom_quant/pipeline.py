from __future__ import annotations

import json
from pathlib import Path

from .evaluation import evaluate_predictions, recommendation_matrix
from .features import build_features
from .ml import save_model, train_model, walk_forward_validate
from .visualization import create_visualizations


def run_training(accounts: list[str] | None = None, output_dir: str = "artifacts") -> dict:
    features = build_features(accounts)
    validation = walk_forward_validate(features)
    if validation.model is None and not features.empty:
        validation.model = train_model(features)
    if validation.model is not None:
        save_model(validation.model, Path(output_dir) / "trading_model.joblib")
    predictions = validation.predictions
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "prediction_table.csv", index=False)
    recommendation_matrix(predictions).to_csv(output / "recommendation_matrix.csv", index=False)
    create_visualizations(predictions, output)
    metrics = evaluate_predictions(predictions)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

