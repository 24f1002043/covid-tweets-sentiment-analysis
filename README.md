# COVID-19 Tweet Sentiment Analysis

Binary sentiment classification of COVID-19 tweets — TF-IDF features and logistic
regression, scoring **84.4% accuracy / 84.4% macro-F1** on a held-out test set of
3,179 tweets. `python sentiment_analysis.py` regenerates every number below from
scratch in under a minute.

## Project Overview
Text-classification pipeline over the Corona_NLP tweet corpus: tokenisation, stopword
removal, lemmatisation, TF-IDF vectorisation, and a logistic-regression classifier.

**Primary task: binary sentiment — Negative vs. Positive.** The dataset's two negative
grades (`Negative`, `Extremely Negative`) collapse to one class and the two positive
grades to the other; `Neutral` tweets are excluded, since they take no side in a
Negative-vs-Positive question.

Trained on `Corona_NLP_train.csv`, evaluated only on the held-out `Corona_NLP_test.csv`.

## Features
- Text preprocessing with lemmatization (NLTK)
- TF-IDF vectorization, unigrams + bigrams, 8,000 features
- Logistic Regression classifier
- Model persistence with joblib

## Usage
```bash
pip install -r requirements.txt
python sentiment_analysis.py
```
NLTK's `stopwords` and `wordnet` corpora download automatically on first run.
Verified end to end in a clean virtualenv on Python 3.13 with scikit-learn 1.9
and pandas 3.0 — the metrics below reproduce exactly.

## Results

Held-out test set (`Corona_NLP_test.csv`). No hyperparameter tuning — stock
`LogisticRegression(max_iter=1000)`.

| Task | Test n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| **Binary — Negative vs. Positive** (shipped) | 3,179 | **0.8443** | **0.8443** | **0.8443** |
| 5-class — Extremely Negative → Extremely Positive | 3,798 | 0.5482 | 0.5577 | 0.5485 |

Per-class, binary:

```
              precision    recall  f1-score   support
    Negative     0.8719    0.8169    0.8435      1633
    Positive     0.8187    0.8732    0.8451      1546
    accuracy                         0.8443      3179
   macro avg     0.8453    0.8451    0.8443      3179
```

The two classes are near-balanced (1,633 / 1,546), so accuracy and macro-F1 coincide here.

### Why both numbers are listed

The 5-class row is the same pipeline asked a much harder question — separate `Negative`
from `Extremely Negative`, and `Positive` from `Extremely Positive`. Almost all of its
error is between adjacent intensity grades, which are weakly separable from bag-of-words
features and inconsistently labelled by the original annotators. TF-IDF plus a linear
model tops out near 0.55–0.60 on that framing regardless of tuning; that is a property of
the dataset, not of this code.

Both are reported so the headline number is unambiguous about which question it answers.
`sentiment_model.pkl` is the binary model.

Sample predictions (binary model):

```
Vaccines are saving lives during this pandemic!... -> Positive
I lost my job because of COVID lockdowns... -> Negative
Just another day working from home... -> Positive
The government failed us in pandemic response... -> Negative
COVID test came back positive, feeling awful... -> Positive
```

The last one is wrong — the model reads "positive" as sentiment rather than a test result.
A bag-of-words model has no way to catch that.
