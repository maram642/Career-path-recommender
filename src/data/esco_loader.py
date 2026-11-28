"""Robust, non-mutating loaders for ESCO CSV files."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

LOGGER = logging.getLogger(__name__)


def detect_delimiter(path: Path, encoding: str = "utf-8-sig") -> str:
    with path.open("r", encoding=encoding, newline="") as stream:
        sample = stream.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def load_esco_csv(path: Path, required_columns: Iterable[str] = ()) -> pd.DataFrame:
    """Load a CSV as strings and fail explicitly on encoding/schema/parser errors."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ESCO file not found: {path}")
    errors: list[Exception] = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            frame = pd.read_csv(
                path,
                sep=detect_delimiter(path, encoding),
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
                on_bad_lines="error",
            )
            frame.columns = [str(column).strip() for column in frame.columns]
            missing = set(required_columns) - set(frame.columns)
            if missing:
                raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
            LOGGER.info("Loaded %s rows from %s", len(frame), path)
            return frame
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
            errors.append(error)
    raise ValueError(f"Unable to load {path}: {'; '.join(str(error) for error in errors)}")


def discover_csv_files(raw_dir: Path) -> list[Path]:
    """Return all raw CSVs in deterministic order."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw ESCO directory not found: {raw_dir}")
    return sorted(raw_dir.glob("*.csv"))
