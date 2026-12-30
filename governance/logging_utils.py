"""One JSON line per request or run in logs/app.jsonl."""

import json
import logging
from datetime import datetime, timezone

import config


def write_log(type_: str, trace_id: str = "", **fields) -> None:
    """Add one line. Pass only masked text: never keys, personal data or full articles."""
    line = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trace_id": trace_id,
        "type": type_,
        **fields,
    }
    try:
        config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with config.LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(config.redact(json.dumps(line, ensure_ascii=False)) + "\n")
    except OSError as error:  # a logging problem must not break an answer
        logging.warning("Could not write the log (%s)", type(error).__name__)
