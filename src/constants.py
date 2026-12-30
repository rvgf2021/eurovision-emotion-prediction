"""Canonical labels and notebook-compatible feature names."""

ROBERTA_MODEL = "j-hartmann/emotion-english-roberta-large"
XLMR_MODEL = "tabularisai/multilingual-emotion-classification"

ROBERTA_LABELS = (
    "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise",
)
XLMR_LABELS = (
    "anger", "contempt", "disgust", "fear", "frustration", "gratitude",
    "joy", "love", "neutral", "sadness", "surprise",
)
NRC_EMOTIONS = (
    "anger", "anticipation", "disgust", "fear", "joy", "sadness",
    "surprise", "trust",
)
NRC_LABELS = NRC_EMOTIONS + ("negative", "positive")
EXTRACTORS = ("roberta", "xlmr", "nrc", "vad", "vader")

ROBERTA_COLUMNS = (
    [f"roberta_{label}" for label in ROBERTA_LABELS]
    + ["roberta_dominant", "roberta_confidence", "roberta_negativity", "roberta_positivity"]
)
XLMR_COLUMNS = (
    [f"xlmr_{label}" for label in XLMR_LABELS]
    + ["xlmr_dominant", "xlmr_dominant_score"]
)
NRC_COLUMNS = (
    [f"nrc_{label}_freq" for label in NRC_LABELS]
    + ["nrc_dominant", "nrc_emotion_ratio"]
)
VAD_COLUMNS = ["vad_valence", "vad_arousal", "vad_dominance", "vad_quadrant"]
VADER_COLUMNS = [
    "sentiment_neg", "sentiment_neu", "sentiment_pos", "sentiment_compound",
    "sentiment_polarity", "sentiment_intensity",
]
REQUIRED_COLUMNS = {
    "roberta": ROBERTA_COLUMNS,
    "xlmr": XLMR_COLUMNS,
    "nrc": NRC_COLUMNS,
    "vad": VAD_COLUMNS,
    "vader": VADER_COLUMNS,
}

# Aliases are checked in order; explicit CLI choices always take precedence.
ENGLISH_LYRICS_ALIASES = (
    "lyrics_english", "english_lyrics", "english_translation",
    "translated_lyrics", "translation", "lyrics",
)
ORIGINAL_LYRICS_ALIASES = ("lyrics_original", "original_lyrics", "lyrics")
