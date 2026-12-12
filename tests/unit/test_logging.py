from __future__ import annotations

import json
import logging
from pathlib import Path

from ai_trader.logging_setup import REDACTED, redact, setup_logging


def test_redact_masks_secret_values() -> None:
    text = "login=12345678 password: hunter2 api_key='abc' account 99887766"
    out = redact(text)
    for secret in ("12345678", "hunter2", "abc", "99887766"):
        assert secret not in out
    assert out.count(REDACTED) == 4


def test_redact_keeps_normal_text() -> None:
    assert redact("spread is 25 points") == "spread is 25 points"


def test_file_log_is_jsonl_utc_and_redacted(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "run.jsonl"
    logger = setup_logging("INFO", log_file)
    logging.getLogger("ai_trader.test").info("connected login=%s", 5551234)
    for handler in logger.handlers:
        handler.flush()
    record = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["ts"].endswith("Z")
    assert "5551234" not in record["message"]
    setup_logging("INFO")  # close the file handler
