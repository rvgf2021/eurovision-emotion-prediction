"""Command-line interface for the Eurovision emotion feature pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .constants import (
    ENGLISH_LYRICS_ALIASES,
    EXTRACTORS,
    ORIGINAL_LYRICS_ALIASES,
    ROBERTA_MODEL,
    XLMR_MODEL,
)
from .data import (
    DataValidationError,
    add_row_keys,
    clean_text_series,
    read_lyrics,
    resolve_column,
)
from .pipeline import EmotionPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eurovision-emotion",
        description="Build notebook-compatible emotion features from song lyrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="Lyrics/metadata dataset")
    parser.add_argument("--output", type=Path, help="Destination CSV")
    parser.add_argument("--lyrics-column", help="English lyrics/translation column (auto-detected by default)")
    parser.add_argument("--original-lyrics-column", help="Original-language lyrics for XLM-R")
    parser.add_argument("--id-column", help="Unique, non-missing song ID for safe checkpoint resume")
    parser.add_argument("--sheet-name", default="0", help="Excel sheet name or zero-based index")
    parser.add_argument("--extractors", default=",".join(EXTRACTORS), help="Comma-separated subset")
    parser.add_argument("--roberta-model", default=ROBERTA_MODEL)
    parser.add_argument("--xlmr-model", default=XLMR_MODEL)
    parser.add_argument("--roberta-revision", help="Optional immutable Hugging Face commit/tag")
    parser.add_argument("--xlmr-revision", help="Optional immutable Hugging Face commit/tag")
    parser.add_argument("--nrc-lexicon", type=Path, help="Local NRC EmoLex text file")
    parser.add_argument("--vad-lexicon", type=Path, help="Local NRC-VAD text file")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8, help="Transformer chunks per forward pass")
    parser.add_argument("--max-length", type=int, default=512, help="Tokens per chunk, including special tokens")
    parser.add_argument("--stride", type=int, default=64, help="Overlapping tokens between adjacent chunks")
    parser.add_argument("--checkpoint-interval", type=int, default=32, help="Songs between atomic checkpoint writes")
    parser.add_argument("--resume", action="store_true", help="Resume matching extractor checkpoints")
    parser.add_argument("--force", action="store_true", help="Replace existing output/checkpoints")
    parser.add_argument("--offline", action="store_true", help="Use only locally cached Hugging Face files")
    parser.add_argument("--validate-only", action="store_true", help="Validate input and report lyrics coverage; do not extract")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        sheet: str | int = int(args.sheet_name) if args.sheet_name.isdigit() else args.sheet_name
        source = read_lyrics(args.input, sheet)
        english_column = resolve_column(
            source, args.lyrics_column, ENGLISH_LYRICS_ALIASES, "English lyrics"
        )
        try:
            xlmr_column = resolve_column(
                source, args.original_lyrics_column, ORIGINAL_LYRICS_ALIASES, "original lyrics"
            )
        except DataValidationError:
            if args.original_lyrics_column:
                raise
            xlmr_column = english_column
        english = clean_text_series(source[english_column])
        xlmr_texts = clean_text_series(source[xlmr_column])
        keys = add_row_keys(source, args.id_column)
        logging.info(
            "Validated %d rows | English='%s' (%d non-empty) | XLM-R='%s' (%d non-empty)",
            len(source), english_column, int(english.ne("").sum()),
            xlmr_column, int(xlmr_texts.ne("").sum()),
        )
        if not args.id_column:
            logging.warning(
                "No --id-column supplied: checkpoints use input row positions. "
                "Keep row order unchanged when resuming."
            )
        if args.validate_only:
            return 0
        if not args.output:
            raise DataValidationError("--output is required unless --validate-only is used.")
        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        extractors = tuple(item.strip().casefold() for item in args.extractors.split(",") if item.strip())
        config = PipelineConfig(
            output=args.output,
            extractors=extractors,
            roberta_model=args.roberta_model,
            xlmr_model=args.xlmr_model,
            roberta_revision=args.roberta_revision,
            xlmr_revision=args.xlmr_revision,
            nrc_lexicon=args.nrc_lexicon,
            vad_lexicon=args.vad_lexicon,
            device=args.device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            stride=args.stride,
            checkpoint_interval=args.checkpoint_interval,
            local_files_only=args.offline,
            resume=args.resume,
            force=args.force,
        )
        EmotionPipeline(config).run(
            source, keys, english, xlmr_texts, args.input, english_column, xlmr_column
        )
        return 0
    except (DataValidationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
