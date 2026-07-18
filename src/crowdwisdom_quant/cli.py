from __future__ import annotations

import argparse
import logging

from .database import init_database
from .ingestion import fetch_apify_events, load_trades_csv, store_macro_events
from .pipeline import run_training
from .settings import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="CrowdWisdom Trading Quant pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db")
    events = sub.add_parser("ingest-events"); events.add_argument("--days", type=int, default=180)
    trades = sub.add_parser("ingest-trades"); trades.add_argument("csv")
    train = sub.add_parser("train"); train.add_argument("--accounts", nargs="*"); train.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args(); configure_logging(); init_database()
    if args.command == "init-db": logging.info("Database initialized")
    elif args.command == "ingest-events": logging.info("Stored %s macro events", store_macro_events(fetch_apify_events(args.days)))
    elif args.command == "ingest-trades": logging.info("Stored %s trades", load_trades_csv(args.csv))
    else: logging.info("Metrics: %s", run_training(args.accounts, args.output_dir))


if __name__ == "__main__":
    main()

