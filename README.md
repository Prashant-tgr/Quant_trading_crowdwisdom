# CrowdWisdomTrading Quant

An end-to-end, UTC-normalized ML pipeline for predicting trade PnL and ranking strategy/simulation permutations from trading logs and macroeconomic events.

## Setup

Create a virtual environment and install the pinned dependency ranges:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `APIFY_TOKEN` plus either `APIFY_DATASET_ID` or `APIFY_ACTOR_ID` in `.env`. Apify records are expected to contain a timestamp/date and event/name; all other standard macro fields are optional.

## CSV contract

Trading CSV files must contain `timestamp`, `account_id`, and `pnl`. Optional columns are `simulation_id`, `symbol`, `direction`, `quantity`, and `price`. Timestamps with or without time-zone offsets are accepted and converted to UTC.

## Run

```powershell
$env:PYTHONPATH = "src"
python -m crowdwisdom_quant.cli init-db
python -m crowdwisdom_quant.cli ingest-events --days 180
python -m crowdwisdom_quant.cli ingest-trades data/raw/trades.csv
python -m crowdwisdom_quant.cli train --accounts account_a account_b #account_a and account_b are placeholders here
python -m crowdwisdom_quant.cli train #use this only to train on all accounts
```

Outputs appear in `artifacts/`:

- `prediction_table.csv` — out-of-sample walk-forward predictions
- `recommendation_matrix.csv` — ranked simulation strategies
- `heatmap.png`, `equity_curve.png`, `predicted_vs_actual.png`
- `metrics.json` and `trading_model.joblib`

Walk-forward validation uses a trailing 30-day train window and following 7-day test window. Metrics include RMSE, MAE, Sharpe, Sortino, and maximum drawdown. A model is also fitted on all available records for deployment after validation completes.

## Project layout

```text
src/crowdwisdom_quant/  pipeline modules
scripts/                operational helpers
data/                   local SQLite database and input files (ignored)
artifacts/              models, predictions, charts (ignored)
```

## Notes

The target is realized trade PnL. This makes the output a predicted-PnL ranking of simulation IDs; change `pnl` in `ml.py` if a different strategy target is introduced. Macro-event schema adapters are deliberately isolated in `ingestion.py` because Apify actor field names vary.

