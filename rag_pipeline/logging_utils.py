"""Terminal output: one clear block per pipeline step (assignment requirement)."""

import logging
import sys

WIDTH = 72


def get_logger(name: str = "rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("  %(levelname)-7s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def step_header(number: int, title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f" STEP {number}: {title}")
    print("=" * WIDTH)


def kv(key: str, value) -> None:
    print(f"  {key:<28} {value}")


def preview(text: str, limit: int = 300) -> None:
    snippet = text[:limit].replace("\n", "\n  | ")
    print("  | " + snippet + ("..." if len(text) > limit else ""))
