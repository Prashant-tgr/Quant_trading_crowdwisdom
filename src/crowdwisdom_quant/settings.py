from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///data/crowdwisdom_quant.db")
    apify_token: str | None = os.getenv("APIFY_TOKEN") or None
    apify_dataset_id: str | None = os.getenv("APIFY_DATASET_ID") or None
    apify_actor_id: str | None = os.getenv("APIFY_ACTOR_ID") or None
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def apify_actor_input(self) -> dict:
        raw = os.getenv("APIFY_ACTOR_INPUT_JSON", "{}")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("APIFY_ACTOR_INPUT_JSON must be valid JSON") from exc


settings = Settings()


def configure_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("logs/pipeline.log")],
    )

