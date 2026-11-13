# COVID-19 Tweet Sentiment Analysis

Binary sentiment classification of COVID-19 tweets using TF-IDF and logistic regression. Gets 84.4% accuracy and 84.4% macro-F1 on a held-out test set of 3,179 tweets. Running `python sentiment_analysis.py` reproduces all the numbers below in under a minute.

## Overview

Pipeline on the Corona_NLP tweet dataset: tokenization, stopword removal, lemmatization, TF-IDF, logistic regression.

Main task is Negative vs Positive. `Negative` and `Extremely Negative` are merged into one class, `Positive` and `Extremely Positive` into the other, and `Neutral` tweets are dropped.

Trained on `Corona_NLP_train.csv`, evaluated only on `Corona_NLP_test.csv`.

- Preprocessing with NLTK lemmatization
- TF-IDF with unigrams and bigrams, 8,000 features
- Logistic regression
- Model saved with joblib

## Usage

```bash
pip install -r requirements.txt
python sentiment_analysis.py
```

NLTK `stopwords` and `wordnet` are downloaded on the first run. Tested in a clean virtualenv with Python 3.13, scikit-learn 1.9 and pandas 3.0; the metrics below reproduce exactly.

## Results

Test set is `Corona_NLP_test.csv`. No tuning, default `LogisticRegression(max_iter=1000)`.

| Task | Test n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| Binary, Negative vs Positive (saved model) | 3,179 | 0.8443 | 0.8443 | 0.8443 |
| 5-class, Extremely Negative to Extremely Positive | 3,798 | 0.5482 | 0.5577 | 0.5485 |

Per class, binary:

```
              precision    recall  f1-score   support
    Negative     0.8719    0.8169    0.8435      1633
    Positive     0.8187    0.8732    0.8451      1546
    accuracy                         0.8443      3179
   macro avg     0.8453    0.8451    0.8443      3179
```

The classes are close to balanced (1,633 / 1,546), so accuracy and macro-F1 are the same.

The 5-class result uses the same pipeline but has to separate `Negative` from `Extremely Negative` and `Positive` from `Extremely Positive`. Most errors are between neighbouring grades, which bag-of-words features can't separate well and which the original labels are inconsistent on. TF-IDF with a linear model stays around 0.55-0.60 on this setup regardless of tuning.

`sentiment_model.pkl` is the binary model.

Sample predictions:

```
Vaccines are saving lives during this pandemic!... -> Positive
I lost my job because of COVID lockdowns... -> Negative
Just another day working from home... -> Positive
The government failed us in pandemic response... -> Negative
```
