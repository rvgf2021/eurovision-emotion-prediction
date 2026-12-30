"""Batched transformer inference with overlapping chunks and score aggregation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .constants import ROBERTA_LABELS, XLMR_LABELS

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransformerSettings:
    model_name: str
    revision: str | None = None
    device: str = "auto"
    batch_size: int = 8
    max_length: int = 512
    stride: int = 64
    local_files_only: bool = False

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.max_length < 8:
            raise ValueError("max_length must be at least 8.")
        if self.stride < 0 or self.stride >= self.max_length - 2:
            raise ValueError("stride must be non-negative and smaller than max_length - 2.")


class TransformerEmotionExtractor:
    """Shared implementation for RoBERTa softmax and XLM-R sigmoid heads."""

    def __init__(
        self,
        prefix: Literal["roberta", "xlmr"],
        labels: tuple[str, ...],
        activation: Literal["softmax", "sigmoid"],
        settings: TransformerSettings,
    ) -> None:
        settings.validate()
        self.prefix = prefix
        self.labels = labels
        self.activation = activation
        self.settings = settings
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Transformer extractors require 'torch' and 'transformers'. "
                "Install the project dependencies first."
            ) from exc
        self.torch = torch
        self.device = self._select_device(settings.device)
        load_options = {
            "revision": settings.revision,
            "local_files_only": settings.local_files_only,
        }
        LOGGER.info("Loading %s on %s", settings.model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_name, **load_options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            settings.model_name, **load_options
        )
        self.model.to(self.device)
        self.model.eval()
        raw_labels = getattr(self.model.config, "id2label", {})
        self.model_labels = {
            int(index): str(label).casefold() for index, label in raw_labels.items()
        }
        observed = set(self.model_labels.values())
        if observed != set(labels):
            raise ValueError(
                f"Model {settings.model_name} exposes labels {sorted(observed)}, "
                f"but {prefix} requires {sorted(labels)}. Choose a compatible checkpoint."
            )

    def _select_device(self, requested: str) -> str:
        if requested != "auto":
            if requested == "cuda" and not self.torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available.")
            return requested
        if self.torch.cuda.is_available():
            return "cuda"
        if hasattr(self.torch.backends, "mps") and self.torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _probabilities(self, text: str) -> tuple[np.ndarray, int]:
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.settings.max_length,
            stride=self.settings.stride,
            return_overflowing_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        encoded.pop("overflow_to_sample_mapping", None)
        chunk_count = int(encoded["input_ids"].shape[0])
        weighted = np.zeros(len(self.labels), dtype=np.float64)
        total_weight = 0.0
        autocast_device = "cuda" if self.device == "cuda" else "cpu"
        use_autocast = self.device == "cuda"
        with self.torch.inference_mode():
            for start in range(0, chunk_count, self.settings.batch_size):
                stop = start + self.settings.batch_size
                batch = {
                    key: value[start:stop].to(self.device)
                    for key, value in encoded.items()
                }
                with self.torch.autocast(
                    device_type=autocast_device,
                    dtype=self.torch.float16,
                    enabled=use_autocast,
                ):
                    logits = self.model(**batch).logits.float()
                    if self.activation == "softmax":
                        probabilities = self.torch.softmax(logits, dim=-1)
                    else:
                        probabilities = self.torch.sigmoid(logits)
                weights = batch["attention_mask"].sum(dim=1).detach().cpu().numpy()
                values = probabilities.detach().cpu().numpy().astype(np.float64)
                # Reorder model-head outputs into the canonical schema.
                order = [next(i for i, name in self.model_labels.items() if name == label)
                         for label in self.labels]
                values = values[:, order]
                weighted += (values * weights[:, None]).sum(axis=0)
                total_weight += float(weights.sum())
        if total_weight == 0:
            raise RuntimeError("Tokenisation produced no usable tokens.")
        return weighted / total_weight, chunk_count

    def extract(self, keys: pd.Series, texts: pd.Series) -> pd.DataFrame:
        records: list[dict] = []
        for key, text in zip(keys.astype(str), texts, strict=True):
            record: dict = {"_row_key": key, f"meta_{self.prefix}_status": "ok"}
            if not text:
                record[f"meta_{self.prefix}_status"] = "empty_lyrics"
                record[f"meta_{self.prefix}_chunks"] = 0
                record.update({f"{self.prefix}_{label}": np.nan for label in self.labels})
                if self.prefix == "roberta":
                    record.update({
                        "roberta_dominant": pd.NA, "roberta_confidence": np.nan,
                        "roberta_negativity": np.nan, "roberta_positivity": np.nan,
                    })
                else:
                    record.update({"xlmr_dominant": pd.NA, "xlmr_dominant_score": np.nan})
                records.append(record)
                continue
            scores, chunks = self._probabilities(text)
            record[f"meta_{self.prefix}_chunks"] = chunks
            record.update({f"{self.prefix}_{label}": float(scores[i])
                           for i, label in enumerate(self.labels)})
            dominant = self.labels[int(np.argmax(scores))]
            record[f"{self.prefix}_dominant"] = dominant
            if self.prefix == "roberta":
                values = dict(zip(self.labels, scores, strict=True))
                record.update({
                    "roberta_confidence": float(scores.max()),
                    # These two composites reproduce the notebook's definitions.
                    "roberta_negativity": float(values["anger"] + values["fear"] + values["sadness"]),
                    "roberta_positivity": float(values["joy"] + values["surprise"]),
                })
            else:
                record["xlmr_dominant_score"] = float(scores.max())
            records.append(record)
        return pd.DataFrame.from_records(records)


def make_roberta(settings: TransformerSettings) -> TransformerEmotionExtractor:
    return TransformerEmotionExtractor("roberta", ROBERTA_LABELS, "softmax", settings)


def make_xlmr(settings: TransformerSettings) -> TransformerEmotionExtractor:
    return TransformerEmotionExtractor("xlmr", XLMR_LABELS, "sigmoid", settings)
