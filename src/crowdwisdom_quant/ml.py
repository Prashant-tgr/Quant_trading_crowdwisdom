from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

FEATURE_COLUMNS = ["hour", "weekday", "month", "minutes_since_event", "minutes_until_event", "event_type", "forecast", "actual", "surprise_score", "previous_trade_pnl", "rolling_pnl", "rolling_win_rate", "direction", "simulation_id"]
CATEGORICAL_COLUMNS = ["event_type", "direction", "simulation_id"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


def build_model() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([( "impute", SimpleImputer(strategy="median"))]), NUMERIC_COLUMNS),
        ("categorical", Pipeline([( "impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_COLUMNS),
    ])
    return Pipeline([( "features", preprocessor), ("model", XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror", random_state=42, n_jobs=1))])


def train_model(frame: pd.DataFrame) -> Pipeline:
    if frame.empty:
        raise ValueError("No cleaned trades are available for model training")
    model = build_model()
    model.fit(frame[FEATURE_COLUMNS], frame["pnl"])
    return model


def save_model(model: Pipeline, path: str | Path = "artifacts/trading_model.joblib") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return output


@dataclass
class ValidationResult:
    predictions: pd.DataFrame
    model: Pipeline | None


def walk_forward_validate(frame: pd.DataFrame, train_days: int = 30, test_days: int = 7) -> ValidationResult:
    prediction_columns = ["id", "trade_time", "account_id", "simulation_id", "pnl", "predicted_pnl"]
    if frame.empty:
        return ValidationResult(pd.DataFrame(columns=prediction_columns), None)
    frame = frame.sort_values("trade_time").reset_index(drop=True)
    start = frame.trade_time.min().normalize() + pd.Timedelta(days=train_days)
    end = frame.trade_time.max().normalize()
    outputs, latest_model = [], None
    while start <= end:
        train_start, test_end = start - pd.Timedelta(days=train_days), start + pd.Timedelta(days=test_days)
        train = frame[(frame.trade_time >= train_start) & (frame.trade_time < start)]
        test = frame[(frame.trade_time >= start) & (frame.trade_time < test_end)]
        if len(train) >= 20 and not test.empty:
            latest_model = train_model(train)
            result = test[["id", "trade_time", "account_id", "simulation_id", "pnl"]].copy()
            result["predicted_pnl"] = latest_model.predict(test[FEATURE_COLUMNS])
            outputs.append(result)
        start = test_end
    return ValidationResult(pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=prediction_columns), latest_model)
