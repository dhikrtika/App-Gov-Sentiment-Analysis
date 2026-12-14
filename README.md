# SentimJKN: Do star ratings match what users actually write?

Sentiment analysis of **122K user reviews of mobileJKN**, Indonesia's national health-insurance app (June 2016 to November 2021). The project checks whether a review's star rating agrees with the sentiment of its text, compares classic text-classification models, and tracks how sentiment changes across app versions and years.

**Live dashboard:** https://app-gov-sentiment-analysis-4cksaibcskj9omq2vcrdsc.streamlit.app/

![Rating vs text sentiment over time](reports/trend_text_vs_rating.png)

## Key findings

| Question | Result |
|---|---|
| Do two humans agree on a review's sentiment? | Yes. Cohen's κ = 0.74 between annotators on 400 hand-labelled reviews. |
| Do star ratings match the human-labelled sentiment? | Only moderately. κ = 0.37 overall. |
| Does the English lexicon VADER work on Indonesian reviews? | Poorly. κ = 0.18 against the human labels. |
| Best text classifier | TF-IDF + Logistic Regression: macro-F1 **0.66** (5-fold CV) vs **0.23** for a majority-class baseline. Test set: accuracy 0.81, macro-F1 0.65. |

Model comparison (5-fold cross-validation, class-balanced where noted):

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority-class baseline | 0.233 | 0.538 |
| **TF-IDF + Logistic Regression (balanced)** | **0.660** | 0.816 |
| TF-IDF + LinearSVC (balanced) | 0.648 | 0.842 |
| TF-IDF + Complement Naive Bayes | 0.614 | 0.850 |
| TF-IDF + Multinomial Naive Bayes | 0.596 | 0.862 |

The model was chosen on macro-F1, not accuracy, because the classes are imbalanced (54% positive, 39% negative, 7% neutral).

## Data

[IGAR: Indonesian Government App Review Dataset](https://doi.org/10.17632/7zryc6k76z.3) (Isnan & Pardamean, 2025, Mendeley Data). I used the mobileJKN subset: 122,099 reviews after removing empty and duplicate rows, covering 46 app versions. Training labels come from the star rating (1-2 = negative, 3 = neutral, 4-5 = positive).

## What I built

1. **EDA** (`src/eda.py`): label distribution, reviews per version, data quality checks.
2. **Preprocessing** (`src/preprocess.py`): text cleaning and a train/test split grouped by cleaned text, so duplicate reviews can't leak across the split.
3. **Label validation** (`src/label_check.py`): rating vs VADER vs manual annotation, with Cohen's κ. Annotated two of my classmate.
4. **Model comparison** (`src/train_eval.py`): four classifiers, a class-balancing ablation, and a paired t-test across CV folds.
5. **Version and time trends** (`src/version_trend.py`): out-of-fold text predictions, sentiment per app version and per year, and tests between consecutive versions.
6. **Dashboard** (`app/streamlit_app.py`): Streamlit app that only reads the saved outputs and the saved model (`models/tfidf_lr_balanced.joblib`); it never retrains.
7. **Try it yourself** (dashboard tab *Coba Prediksi*): type a review, or upload a CSV of reviews (up to 50,000 rows), and the main model predicts Positive / Neutral / Negative with class probabilities and the words that pushed the prediction. Input is cleaned with the same `clean_text` as the training data and is not stored.

## Limitations

- **Neutral reviews are hard.** Recall for the Neutral class is only about 0.29 on the test set. Neutral is just 7% of the data.
- **Training labels come from star ratings,** which my own annotation shows only partly match the text.
- **Trends are associations, not causes.** A sentiment change between versions doesn't prove the update caused it.
- Stopword removal and slang normalisation are implemented as options but not used in the reported results.
- Reviews without an app version (about 17%) are excluded from the per-version analysis.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/streamlit_app.py     # dashboard runs without the raw dataset
```

To rerun the whole pipeline, download the IGAR dataset into `data/raw/` and run, in order: `eda.py`, `preprocess.py`, `label_check.py`, `train_eval.py`, `version_trend.py` (all in `src/`). Settings (seed 42, paths, thresholds) are in `src/config.py`.

## Author

Dhika Artika.
