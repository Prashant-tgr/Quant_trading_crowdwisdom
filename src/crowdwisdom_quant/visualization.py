from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def create_visualizations(predictions: pd.DataFrame, output_dir: str | Path = "artifacts") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if predictions.empty:
        return
    data = predictions.copy()
    data["trade_time"] = pd.to_datetime(data["trade_time"], utc=True)
    data["hour"], data["weekday"] = data.trade_time.dt.hour, data.trade_time.dt.day_name().str[:3]
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    heatmap = data.pivot_table(index="weekday", columns="hour", values="pnl", aggfunc="mean").reindex(weekdays)
    plt.figure(figsize=(14, 5)); sns.heatmap(heatmap, cmap="RdYlGn", center=0); plt.title("Average PnL by Hour and Day"); plt.tight_layout(); plt.savefig(output / "heatmap.png", dpi=160); plt.close()
    data = data.sort_values("trade_time")
    plt.figure(figsize=(12, 5)); plt.plot(data.trade_time, data.pnl.cumsum(), label="Actual"); plt.plot(data.trade_time, data.predicted_pnl.cumsum(), label="Predicted"); plt.title("Equity Curve"); plt.legend(); plt.tight_layout(); plt.savefig(output / "equity_curve.png", dpi=160); plt.close()
    plt.figure(figsize=(6, 6)); plt.scatter(data.pnl, data.predicted_pnl, alpha=.55); low, high = min(data.pnl.min(), data.predicted_pnl.min()), max(data.pnl.max(), data.predicted_pnl.max()); plt.plot([low, high], [low, high], "r--"); plt.xlabel("Actual PnL"); plt.ylabel("Predicted PnL"); plt.title("Predicted vs Actual"); plt.tight_layout(); plt.savefig(output / "predicted_vs_actual.png", dpi=160); plt.close()

