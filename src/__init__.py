"""Reproducible emotion feature extraction for Eurovision lyrics."""

__version__ = "1.0.0"

from .pipeline import EmotionPipeline, PipelineConfig

__all__ = ["EmotionPipeline", "PipelineConfig", "__version__"]
