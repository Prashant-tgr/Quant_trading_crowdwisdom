from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select

from .database import SessionLocal
from .models import MacroEvent, Trade


def load_clean_trades(accounts: list[str] | None = None) -> pd.DataFrame:
    with SessionLocal() as session:
        trades = pd.read_sql(select(Trade), session.connection())
    if trades.empty:
        return trades
    trades["trade_time"] = pd.to_datetime(trades["trade_time"], utc=True)
    trades = trades.dropna(subset=["trade_time", "account_id", "pnl"]).copy()
    if accounts:
        trades = trades[trades["account_id"].isin(accounts)]
    trades = trades[trades["direction"].fillna("").str.lower().isin(["buy", "sell", "long", "short"]) | trades["direction"].isna()]
    trades = trades.sort_values(["account_id", "trade_time", "id"])
    # A burst inside 500 ms is one logical execution; retain the last record.
    bucket = trades["trade_time"].astype("int64") // 500_000_000
    trades = trades.assign(_bucket=bucket).drop_duplicates(["account_id", "_bucket", "symbol", "direction"], keep="last")
    return trades.drop(columns="_bucket").reset_index(drop=True)


def load_macro_events() -> pd.DataFrame:
    with SessionLocal() as session:
        events = pd.read_sql(select(MacroEvent), session.connection())
    if not events.empty:
        events["event_time"] = pd.to_datetime(events["event_time"], utc=True)
        events = events.sort_values("event_time")
    return events


def build_features(accounts: list[str] | None = None) -> pd.DataFrame:
    trades = load_clean_trades(accounts)
    if trades.empty:
        return trades
    events = load_macro_events()
    trades = trades.sort_values("trade_time").copy()
    trades["hour"] = trades.trade_time.dt.hour
    trades["weekday"] = trades.trade_time.dt.weekday
    trades["month"] = trades.trade_time.dt.month
    trades["previous_trade_pnl"] = trades.groupby("account_id").pnl.shift(1).fillna(0.0)
    trades["rolling_pnl"] = trades.groupby("account_id").pnl.transform(lambda s: s.shift(1).rolling(20, min_periods=1).sum()).fillna(0.0)
    trades["rolling_win_rate"] = trades.groupby("account_id").pnl.transform(lambda s: (s.shift(1) > 0).rolling(20, min_periods=1).mean()).fillna(0.0)
    if events.empty:
        return _no_event_features(trades)
    event_columns = ["event_time", "event_type", "forecast", "actual", "previous"]
    previous = pd.merge_asof(trades, events[event_columns], left_on="trade_time", right_on="event_time", direction="backward")
    future = pd.merge_asof(trades[["trade_time"]], events[event_columns], left_on="trade_time", right_on="event_time", direction="forward", suffixes=("", "_next"))
    previous["minutes_since_event"] = (previous.trade_time - previous.event_time).dt.total_seconds().div(60).fillna(-1)
    previous["minutes_until_event"] = (future.event_time - trades.trade_time).dt.total_seconds().div(60).fillna(-1)
    previous["event_type"] = previous.event_type.fillna("no_event")
    previous["forecast"] = previous.forecast.fillna(0.0)
    previous["actual"] = previous.actual.fillna(0.0)
    previous["surprise_score"] = (previous.actual - previous.forecast).fillna(0.0)
    return previous.drop(columns="event_time")


def _no_event_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame["minutes_since_event"] = -1.0
    frame["minutes_until_event"] = -1.0
    frame["event_type"] = "no_event"
    frame["forecast"] = 0.0
    frame["actual"] = 0.0
    frame["surprise_score"] = 0.0
    return frame

