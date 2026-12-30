# Predicting Eurovision Song Contest Outcomes from Lyrics using a Multi-Source Emotion Extraction Framework

MSc dissertation project (Atlantic Technological University, Letterkenny — graduated with Second Class Honours, Grade 1; dissertation mark 74%).

## About

This project investigates whether automated emotion extraction from song lyrics can characterise emotional content and predict Eurovision Song Contest outcomes. A corpus of 1,722 contest entries (1956–2023) was processed through five complementary extraction methods:

- **RoBERTa** fine-tuned on GoEmotions (27 emotion categories)
- **XLM-R** for cross-lingual emotion analysis
- **NRC Emotion Lexicon**
- **NRC Valence/Arousal/Dominance (VAD) lexicon**
- **VADER** sentiment analysis

Together these produce 64 continuous features and 6 categorical labels per song, supplemented by GloVe and RoBERTa semantic embeddings reduced via principal component analysis (PCA).

**Key findings:** the extractors produce complementary rather than redundant representations of lyrical emotion, and lyric emotion carries strong descriptive signal (mean valence declined 0.172 points from the 1950s to the 2020s, with fear becoming increasingly dominant) but negligible predictive value for contest outcomes — a null result benchmarked against betting-market expectations and a bilateral country-pair voting model. This draws a clear distinction between the descriptive and predictive utility of computational emotion analysis.

## Why this approach?

A single model or lexicon captures only one layer of emotional meaning, so a multi-source framework was used to test whether five complementary extractors together could surface a predictive signal that any one method would miss — particularly important given the cross-lingual, 68-year span of the data. Eurovision was selected as the study domain because of the availability of a rich, structured historical archive, while betting-market and voting-model benchmarks were added to rigorously separate genuine predictive signal from descriptive pattern.

## Repository structure

```
eurovision-emotion-prediction/
├── data/
│   └── README.md          # data sources and corpus construction notes
├── notebooks/             # analysis notebooks (run in the order below)
├── src/                   # extraction and feature-engineering scripts
├── results/               # generated figures, tables and evaluation outputs
├── requirements.txt       # pinned Python dependencies
└── README.md
```

## Requirements

- Python 3.10 or newer
- pip
- A GPU is strongly recommended for the transformer-based extractors (RoBERTa, XLM-R), but the code also runs on CPU — just much more slowly

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/rvgf2021/eurovision-emotion-prediction.git
cd eurovision-emotion-prediction

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data (VADER lexicon and stopwords)
python -m nltk.downloader vader_lexicon stopwords
```

## Data

The source dataset is the publicly available Eurovision dataset (contest metadata and results):

> https://github.com/Spijkervet/eurovision-dataset

Lyrics were collected to build a 1,722-entry corpus spanning 1956–2023. Song lyrics are not redistributed in this repository; see `data/README.md` for exactly how the corpus was assembled and how to recreate it.

## How to run

The project is organised as a pipeline. Run the notebooks in `notebooks/` in this order:

1. **Data preparation** — loads the source dataset, cleans and filters entries, and assembles the lyrics corpus (`data/`).
2. **Feature extraction** — runs the five extractors over the corpus and builds the feature matrix (64 continuous features + 6 categorical labels per song, plus PCA-reduced GloVe/RoBERTa embeddings).
3. **Evaluation and analysis** — descriptive trend analysis, predictive modelling against contest outcomes, and benchmarking against betting-market expectations and a bilateral country-pair voting model.

Each notebook can be opened with:

```bash
jupyter notebook
```

The scripts in `src/` mirror the notebooks and can be run directly:

```bash
python src/<script_name>.py
```

Outputs (figures, tables, processed feature files) are written to `results/`.

## Results

Headline results are described in **About** above. All generated figures and evaluation tables are in `results/` — extractors were found to be complementary rather than redundant, lyric emotion shows clear descriptive trend signal across decades, and predictive value against contest outcomes is negligible relative to betting-market and voting baselines.

## Author

James Byrne — [LinkedIn](https://www.linkedin.com/in/james-byrne-844a83254/)

This project was developed as part of an MSc in Computing in Big Data Analytics and Artificial Intelligence at Atlantic Technological University, Letterkenny.
