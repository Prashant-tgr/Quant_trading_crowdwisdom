from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def evaluate_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    if predictions.empty:
        return {key: float("nan") for key in ("rmse", "mae", "sharpe_ratio", "sortino_ratio", "maximum_drawdown")}
    pnl = predictions["pnl"].astype(float)
    daily = predictions.assign(day=pd.to_datetime(predictions.trade_time, utc=True).dt.date).groupby("day").pnl.sum()
    volatility = daily.std(ddof=1)
    downside = daily[daily < 0].std(ddof=1)
    sharpe = 0.0 if not np.isfinite(volatility) or volatility == 0 else float(np.sqrt(252) * daily.mean() / volatility)
    sortino = 0.0 if not np.isfinite(downside) or downside == 0 else float(np.sqrt(252) * daily.mean() / downside)
    equity = pnl.cumsum()
    drawdown = equity - equity.cummax()
    return {
        "rmse": float(root_mean_squared_error(predictions.pnl, predictions.predicted_pnl)),
        "mae": float(mean_absolute_error(predictions.pnl, predictions.predicted_pnl)),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "maximum_drawdown": float(drawdown.min()),
    }


def recommendation_matrix(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame(columns=["simulation_id", "trades", "expected_pnl", "actual_pnl", "hit_rate"])
    group = predictions.assign(correct=np.sign(predictions.pnl) == np.sign(predictions.predicted_pnl)).groupby("simulation_id", dropna=False)
    return group.agg(trades=("pnl", "size"), expected_pnl=("predicted_pnl", "mean"), actual_pnl=("pnl", "mean"), hit_rate=("correct", "mean")).sort_values("expected_pnl", ascending=False).reset_index()

