# Data
Corpus: 1,722 Eurovision entries, 1956–2023.
Source dataset: https://github.com/Spijkervet/eurovision-dataset
Lyrics were processed with five extraction methods: RoBERTa (GoEmotions),
XLM-R, NRC Emotion Lexicon, NRC VAD, VADER → 64 continuous features +
6 categorical labels per song, plus GloVe/RoBERTa embeddings (PCA-reduced).