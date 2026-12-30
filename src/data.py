"""Input/output, schema validation, and deterministic row identities."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import ENGLISH_LYRICS_ALIASES, ORIGINAL_LYRICS_ALIASES, REQUIRED_COLUMNS


class DataValidationError(ValueError):
    """Raised when input data cannot be processed safely."""


def read_lyrics(path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read CSV/TSV, Excel, Parquet, or JSON without altering source columns."""
    source = Path(path)
    if not source.is_file():
        raise DataValidationError(f"Input file does not exist: {source}")
    suffix = source.suffix.lower()
    try:
        if suffix in {".csv", ".txt"}:
            frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
        elif suffix == ".tsv":
            frame = pd.read_csv(source, sep="\t", encoding="utf-8-sig", low_memory=False)
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(source, sheet_name=sheet_name)
        elif suffix == ".parquet":
            frame = pd.read_parquet(source)
        elif suffix in {".json", ".jsonl", ".ndjson"}:
            frame = pd.read_json(source, lines=suffix != ".json")
        else:
            raise DataValidationError(
                f"Unsupported input format '{suffix}'. Use CSV, TSV, Excel, Parquet, or JSON."
            )
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Could not read {source}: {exc}") from exc
    validate_input_frame(frame)
    return frame


def validate_input_frame(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise DataValidationError("The input dataset has no rows.")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise DataValidationError(f"Duplicate input columns: {duplicates}")
    if any(not isinstance(column, str) or not column.strip() for column in frame.columns):
        raise DataValidationError("Every input column must have a non-empty string name.")


def resolve_column(
    frame: pd.DataFrame,
    requested: str | None,
    aliases: Iterable[str],
    purpose: str,
) -> str:
    if requested:
        if requested not in frame.columns:
            raise DataValidationError(
                f"{purpose} column '{requested}' was not found. Available columns: {list(frame.columns)}"
            )
        return requested
    lookup = {column.casefold(): column for column in frame.columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    raise DataValidationError(
        f"Could not infer the {purpose} column. Specify it explicitly. "
        f"Tried aliases: {list(aliases)}"
    )


def clean_text_series(series: pd.Series) -> pd.Series:
    """Convert missing values to empty strings and normalise line endings only."""
    return series.fillna("").astype(str).str.replace("\r\n?", "\n", regex=True).str.strip()


def add_row_keys(frame: pd.DataFrame, id_column: str | None = None) -> pd.Series:
    """Create deterministic checkpoint keys; positional keys are a documented fallback."""
    if id_column:
        if id_column not in frame.columns:
            raise DataValidationError(f"ID column '{id_column}' does not exist.")
        ids = frame[id_column]
        if ids.isna().any():
            raise DataValidationError(f"ID column '{id_column}' contains missing values.")
        keys = ids.astype(str)
        if keys.duplicated().any():
            examples = keys[keys.duplicated()].head(5).tolist()
            raise DataValidationError(f"ID column '{id_column}' is not unique: {examples}")
        return keys
    return pd.Series((f"row_{index:08d}" for index in range(len(frame))), index=frame.index)


def atomic_write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a complete CSV or leave the previous version untouched."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(payload: dict, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_checkpoint(path: Path, expected_keys: pd.Series, extractor: str) -> pd.DataFrame:
    checkpoint = pd.read_csv(path, low_memory=False)
    required = {"_row_key", *REQUIRED_COLUMNS[extractor]}
    missing = sorted(required.difference(checkpoint.columns))
    if missing:
        raise DataValidationError(f"Checkpoint {path} is missing columns: {missing}")
    if checkpoint["_row_key"].duplicated().any():
        raise DataValidationError(f"Checkpoint {path} contains duplicate row keys.")
    unknown = set(checkpoint["_row_key"].astype(str)).difference(expected_keys.astype(str))
    if unknown:
        raise DataValidationError(
            f"Checkpoint {path} belongs to a different input (unknown row keys: {list(unknown)[:3]})."
        )
    return checkpoint


def merge_feature_frames(
    source: pd.DataFrame,
    keys: pd.Series,
    feature_frames: Iterable[pd.DataFrame],
) -> pd.DataFrame:
    result = source.copy()
    protected = set(result.columns)
    for features in feature_frames:
        overlap = protected.intersection(features.columns).difference({"_row_key"})
        if overlap:
            raise DataValidationError(
                f"Input already contains output columns that would be overwritten: {sorted(overlap)}"
            )
        indexed = features.copy()
        indexed["_row_key"] = indexed["_row_key"].astype(str)
        indexed = indexed.set_index("_row_key")
        aligned = indexed.reindex(keys.astype(str)).reset_index(drop=True)
        result = pd.concat([result.reset_index(drop=True), aligned], axis=1)
        protected.update(features.columns)
    return result


def validate_output_schema(frame: pd.DataFrame, extractors: Iterable[str]) -> None:
    for extractor in extractors:
        missing = set(REQUIRED_COLUMNS[extractor]).difference(frame.columns)
        if missing:
            raise DataValidationError(f"Output is missing {extractor} features: {sorted(missing)}")
    numeric = frame.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy()).any():
        raise DataValidationError("Output contains infinite numeric values.")
