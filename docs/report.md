# CrowdWisdomTrading Quant — Methodology Report

## Objective

Rank trading strategy permutations by expected trade PnL, incorporating execution history and macroeconomic context.

## Method

The pipeline stores raw trades and macro events in SQLite, normalizes all timestamps to UTC, removes exact duplicates, and consolidates execution bursts within 500 ms per account, symbol, and direction. Features capture calendar context, nearest macro event timing and surprise, recent account performance, direction, and simulation ID.

XGBoost regression predicts realized trade PnL. Categorical variables use one-hot encoding with unknown-value handling. Walk-forward validation trains on the preceding 30 days and predicts the subsequent 7 days, preventing future information from entering training windows.

## Evaluation

Prediction accuracy is evaluated with RMSE and MAE. Strategy performance is evaluated from realized out-of-sample PnL with annualized daily Sharpe and Sortino ratios plus maximum drawdown. The recommendation matrix ranks simulation IDs by mean predicted PnL.

## Operational limitations

Macro event payload fields vary by Apify actor and should be confirmed against the selected actor. Financial backtests can be affected by slippage, costs, survivorship bias, data revisions, and regime changes; output is analytical, not investment advice.

