"""NRC EmoLex, NRC-VAD, and VADER feature extraction."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import NRC_EMOTIONS, NRC_LABELS
from .text import match_terms, tokenize


def _normalise_term(term: str) -> str:
    return " ".join(term.strip().casefold().replace("’", "'").split())


def load_nrc_emolex(path: str | Path) -> dict[str, frozenset[str]]:
    """Load either the word-level (3-column) or one-word (11-column) NRC file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"NRC EmoLex file not found: {source}")
    associations: dict[str, set[str]] = {}
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip() or line.lstrip().startswith(("#", ";")):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 3:
                fields = line.strip().split()
            lowered = [field.casefold() for field in fields]
            if "anger" in lowered and ("term" in lowered[0] or "word" in lowered[0]):
                continue
            if len(fields) == 3 and fields[1].casefold() in NRC_LABELS:
                word, emotion, value = fields
                try:
                    active = int(value) == 1
                except ValueError as exc:
                    raise ValueError(f"Invalid NRC value at line {line_number}: {line!r}") from exc
                if active:
                    associations.setdefault(_normalise_term(word), set()).add(emotion.casefold())
            elif len(fields) >= 11:
                word = fields[0]
                labels = NRC_LABELS
                # Official one-word files order: 8 emotions, then negative and positive.
                for label, value in zip(labels, fields[1:11], strict=True):
                    if value == "1":
                        associations.setdefault(_normalise_term(word), set()).add(label)
            else:
                raise ValueError(f"Unrecognised NRC EmoLex format at line {line_number}.")
    if not associations:
        raise ValueError(f"No active associations found in NRC EmoLex file: {source}")
    return {word: frozenset(labels) for word, labels in associations.items()}


def load_nrc_vad(path: str | Path) -> dict[str, tuple[float, float, float]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"NRC-VAD file not found: {source}")
    lexicon: dict[str, tuple[float, float, float]] = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for line_number, fields in enumerate(reader, 1):
            if not fields or not fields[0].strip() or fields[0].lstrip().startswith(("#", ";")):
                continue
            if len(fields) < 4:
                fields = "\t".join(fields).split()
            try:
                values = tuple(float(value) for value in fields[1:4])
            except ValueError:
                if line_number == 1:  # Header row.
                    continue
                raise ValueError(f"Invalid NRC-VAD values at line {line_number}: {fields}") from None
            if any(not 0.0 <= value <= 1.0 for value in values):
                raise ValueError(f"NRC-VAD scores must be in [0, 1] at line {line_number}.")
            lexicon[_normalise_term(fields[0])] = values  # type: ignore[assignment]
    if not lexicon:
        raise ValueError(f"No entries found in NRC-VAD file: {source}")
    return lexicon


class NRCExtractor:
    def __init__(self, lexicon: dict[str, frozenset[str]]) -> None:
        self.lexicon = lexicon

    def extract(self, keys: pd.Series, texts: pd.Series) -> pd.DataFrame:
        records = []
        for key, text in zip(keys.astype(str), texts, strict=True):
            tokens = tokenize(text)
            counts = {label: 0 for label in NRC_LABELS}
            emotional_tokens = 0
            matches = 0
            for _, _, _, emotions in match_terms(tokens, self.lexicon):
                matches += 1
                if emotions.intersection(NRC_EMOTIONS):
                    emotional_tokens += 1
                for emotion in emotions:
                    counts[emotion] += 1
            denominator = max(len(tokens), 1)
            record = {
                "_row_key": key,
                "meta_nrc_status": "ok" if matches else ("empty_lyrics" if not text else "no_matches"),
                "meta_nrc_tokens": len(tokens),
                "meta_nrc_matches": matches,
                **{f"nrc_{label}_freq": counts[label] / denominator if tokens else np.nan
                   for label in NRC_LABELS},
                "nrc_emotion_ratio": emotional_tokens / denominator if tokens else np.nan,
            }
            emotion_counts = {emotion: counts[emotion] for emotion in NRC_EMOTIONS}
            record["nrc_dominant"] = max(emotion_counts, key=emotion_counts.get) if any(
                emotion_counts.values()
            ) else pd.NA
            records.append(record)
        return pd.DataFrame.from_records(records)


class VADExtractor:
    def __init__(self, lexicon: dict[str, tuple[float, float, float]]) -> None:
        self.lexicon = lexicon

    @staticmethod
    def quadrant(valence: float, arousal: float) -> str:
        if valence >= 0.5 and arousal >= 0.5:
            return "happy_excited"
        if valence < 0.5 and arousal >= 0.5:
            return "angry_anxious"
        if valence < 0.5 and arousal < 0.5:
            return "sad_depressed"
        return "calm_peaceful"

    def extract(self, keys: pd.Series, texts: pd.Series) -> pd.DataFrame:
        records = []
        for key, text in zip(keys.astype(str), texts, strict=True):
            tokens = tokenize(text)
            values = np.array(
                [value for _, _, _, value in match_terms(tokens, self.lexicon)], dtype=float
            )
            count = len(values)
            record = {
                "_row_key": key,
                "meta_vad_status": "ok" if count else ("empty_lyrics" if not text else "no_matches"),
                "meta_vad_tokens": len(tokens),
                "meta_vad_matches": count,
            }
            if count:
                means = values.mean(axis=0)
                record.update({
                    "vad_valence": means[0], "vad_arousal": means[1],
                    "vad_dominance": means[2], "vad_quadrant": self.quadrant(means[0], means[1]),
                })
            else:
                record.update({
                    "vad_valence": np.nan, "vad_arousal": np.nan,
                    "vad_dominance": np.nan, "vad_quadrant": pd.NA,
                })
            records.append(record)
        return pd.DataFrame.from_records(records)


class VADERExtractor:
    def __init__(self) -> None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError as exc:
            raise RuntimeError("VADER requires the 'vaderSentiment' package.") from exc
        self.analyser = SentimentIntensityAnalyzer()

    def extract(self, keys: pd.Series, texts: pd.Series) -> pd.DataFrame:
        records = []
        for key, text in zip(keys.astype(str), texts, strict=True):
            if not text:
                records.append({
                    "_row_key": key, "meta_vader_status": "empty_lyrics",
                    "sentiment_neg": np.nan, "sentiment_neu": np.nan,
                    "sentiment_pos": np.nan, "sentiment_compound": np.nan,
                    "sentiment_polarity": pd.NA, "sentiment_intensity": np.nan,
                })
                continue
            scores = self.analyser.polarity_scores(text)
            compound = scores["compound"]
            polarity = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
            records.append({
                "_row_key": key, "meta_vader_status": "ok",
                "sentiment_neg": scores["neg"], "sentiment_neu": scores["neu"],
                "sentiment_pos": scores["pos"], "sentiment_compound": compound,
                "sentiment_polarity": polarity, "sentiment_intensity": abs(compound),
            })
        return pd.DataFrame.from_records(records)
