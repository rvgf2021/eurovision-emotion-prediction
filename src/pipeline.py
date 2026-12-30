"""Resumable orchestration of all feature extractors."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from .constants import EXTRACTORS
from .data import (
    DataValidationError,
    atomic_write_csv,
    atomic_write_json,
    merge_feature_frames,
    read_checkpoint,
    validate_output_schema,
)
from .lexicon_extractors import (
    NRCExtractor,
    VADERExtractor,
    VADExtractor,
    load_nrc_emolex,
    load_nrc_vad,
)
from .transformer_extractors import TransformerSettings, make_roberta, make_xlmr

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    output: Path
    extractors: tuple[str, ...] = EXTRACTORS
    roberta_model: str = "j-hartmann/emotion-english-roberta-large"
    xlmr_model: str = "tabularisai/multilingual-emotion-classification"
    roberta_revision: str | None = None
    xlmr_revision: str | None = None
    nrc_lexicon: Path | None = None
    vad_lexicon: Path | None = None
    device: str = "auto"
    batch_size: int = 8
    max_length: int = 512
    stride: int = 64
    checkpoint_interval: int = 32
    local_files_only: bool = False
    resume: bool = False
    force: bool = False

    def validate(self) -> None:
        if not self.extractors or any(item not in EXTRACTORS for item in self.extractors):
            raise ValueError(f"Extractors must be selected from {EXTRACTORS}.")
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1.")
        if "nrc" in self.extractors and not self.nrc_lexicon:
            raise ValueError("--nrc-lexicon is required when the NRC extractor is enabled.")
        if "vad" in self.extractors and not self.vad_lexicon:
            raise ValueError("--vad-lexicon is required when the VAD extractor is enabled.")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependency_versions() -> dict[str, str]:
    versions = {}
    for package in ("pandas", "numpy", "torch", "transformers", "vaderSentiment"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


class EmotionPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        config.validate()
        self.config = config

    def checkpoint_path(self, extractor: str) -> Path:
        output = self.config.output
        return output.parent / f"{output.stem}.{extractor}.checkpoint.csv"

    def checkpoint_metadata_path(self, extractor: str) -> Path:
        output = self.config.output
        return output.parent / f"{output.stem}.{extractor}.checkpoint.json"

    def _checkpoint_signature(
        self, name: str, keys: pd.Series, texts: pd.Series
    ) -> dict[str, object]:
        text_digest = hashlib.sha256()
        for key, text in zip(keys.astype(str), texts, strict=True):
            text_digest.update(key.encode("utf-8"))
            text_digest.update(b"\0")
            text_digest.update(text.encode("utf-8"))
            text_digest.update(b"\n")
        settings: dict[str, object] = {
            "extractor": name,
            "text_sha256": text_digest.hexdigest(),
            "max_length": self.config.max_length,
            "stride": self.config.stride,
        }
        if name in {"roberta", "xlmr"}:
            settings.update({
                "model": getattr(self.config, f"{name}_model"),
                "revision": getattr(self.config, f"{name}_revision"),
                "batch_size": self.config.batch_size,
            })
        else:
            lexicon_path = self.config.nrc_lexicon if name == "nrc" else self.config.vad_lexicon
            if lexicon_path:
                settings["lexicon_sha256"] = file_sha256(lexicon_path)
        return settings

    def _make_extractor(self, name: str):
        common = {
            "device": self.config.device,
            "batch_size": self.config.batch_size,
            "max_length": self.config.max_length,
            "stride": self.config.stride,
            "local_files_only": self.config.local_files_only,
        }
        if name == "roberta":
            return make_roberta(TransformerSettings(
                self.config.roberta_model, self.config.roberta_revision, **common
            ))
        if name == "xlmr":
            return make_xlmr(TransformerSettings(
                self.config.xlmr_model, self.config.xlmr_revision, **common
            ))
        if name == "nrc":
            return NRCExtractor(load_nrc_emolex(self.config.nrc_lexicon))  # type: ignore[arg-type]
        if name == "vad":
            return VADExtractor(load_nrc_vad(self.config.vad_lexicon))  # type: ignore[arg-type]
        if name == "vader":
            return VADERExtractor()
        raise ValueError(name)

    def _run_extractor(
        self, name: str, keys: pd.Series, texts: pd.Series
    ) -> pd.DataFrame:
        checkpoint = self.checkpoint_path(name)
        metadata_path = self.checkpoint_metadata_path(name)
        signature = self._checkpoint_signature(name, keys, texts)
        completed = pd.DataFrame()
        done_keys: set[str] = set()
        if checkpoint.exists():
            if self.config.resume:
                if not metadata_path.is_file():
                    raise DataValidationError(
                        f"Checkpoint metadata is missing: {metadata_path}. "
                        "Use --force without --resume to rebuild this extractor safely."
                    )
                previous = json.loads(metadata_path.read_text(encoding="utf-8"))
                if previous != signature:
                    raise DataValidationError(
                        f"Checkpoint settings or lyrics changed for {name}. "
                        "Use a new output name or --force without --resume to rebuild it."
                    )
                completed = read_checkpoint(checkpoint, keys, name)
                done_keys = set(completed["_row_key"].astype(str))
                LOGGER.info("Resuming %s: %d rows already complete", name, len(done_keys))
            elif not self.config.force:
                raise DataValidationError(
                    f"Checkpoint already exists: {checkpoint}. Use --resume to continue "
                    "or --force to replace it."
                )
        if not self.config.resume or not checkpoint.exists():
            atomic_write_json(signature, metadata_path)
        pending_positions = [
            position for position, key in enumerate(keys.astype(str)) if key not in done_keys
        ]
        extractor = self._make_extractor(name) if pending_positions else None
        interval = self.config.checkpoint_interval
        for offset in range(0, len(pending_positions), interval):
            positions = pending_positions[offset:offset + interval]
            new_features = extractor.extract(  # type: ignore[union-attr]
                keys.iloc[positions].reset_index(drop=True),
                texts.iloc[positions].reset_index(drop=True),
            )
            completed = pd.concat([completed, new_features], ignore_index=True)
            atomic_write_csv(completed, checkpoint)
            LOGGER.info(
                "%s: %d/%d rows complete", name, len(completed), len(keys)
            )
        if completed.empty:
            raise RuntimeError(f"No features were produced for {name}.")
        return completed

    def run(
        self,
        source: pd.DataFrame,
        keys: pd.Series,
        english_texts: pd.Series,
        xlmr_texts: pd.Series,
        input_path: Path,
        lyrics_column: str,
        xlmr_lyrics_column: str,
    ) -> pd.DataFrame:
        if self.config.output.exists() and not self.config.force:
            raise DataValidationError(
                f"Output already exists: {self.config.output}. Choose another path or use --force."
            )
        feature_frames = []
        for name in self.config.extractors:
            texts = xlmr_texts if name == "xlmr" else english_texts
            feature_frames.append(self._run_extractor(name, keys, texts))
        result = merge_feature_frames(source, keys, feature_frames)
        validate_output_schema(result, self.config.extractors)
        atomic_write_csv(result, self.config.output)
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(input_path.resolve()),
            "input_sha256": file_sha256(input_path),
            "output": str(self.config.output.resolve()),
            "rows": len(result),
            "lyrics_column": lyrics_column,
            "xlmr_lyrics_column": xlmr_lyrics_column,
            "configuration": asdict(self.config),
            "python": platform.python_version(),
            "dependencies": dependency_versions(),
            "aggregation": {
                "long_lyrics": "attention-token-weighted mean of overlapping chunk probabilities",
                "empty_lyrics": "missing features plus meta_<extractor>_status=empty_lyrics",
                "vad": "unweighted mean over matched words/phrases; midpoint=0.5",
                "nrc_frequencies": "association counts divided by Unicode-aware token count",
                "nrc_emotion_ratio": "matched terms with >=1 basic emotion divided by token count",
            },
        }
        atomic_write_json(manifest, self.config.output.with_suffix(".manifest.json"))
        LOGGER.info("Wrote %d rows to %s", len(result), self.config.output)
        return result
