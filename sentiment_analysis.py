# COVID-19 Tweet Sentiment Analysis - Corona_NLP dataset
#
# Primary task: BINARY sentiment (Negative vs Positive). Neutral tweets are excluded.
# Secondary:    the full 5-class task, reported for context.
#
# Both are trained on Corona_NLP_train.csv and scored ONLY on the held-out
# Corona_NLP_test.csv. Nothing here reports a training-set score.
import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

def load_data(path):
    encodings = ['utf-8', 'latin1', 'iso-8859-1']
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding, usecols=['OriginalTweet', 'Sentiment'])
        except (UnicodeDecodeError, KeyError):
            continue
    raise ValueError(f"Failed to load {path}")

train_df = load_data('Corona_NLP_train.csv')
test_df = load_data('Corona_NLP_test.csv')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)  # URLs
    text = re.sub(r'\@\w+|\#\w+', '', text)  # Mentions/hashtags
    text = re.sub(r'[^\w\s]', '', text)  # Punctuation
    words = [lemmatizer.lemmatize(word) for word in text.split()
             if word not in stop_words and len(word) > 2]
    return ' '.join(words)

print("Preprocessing tweets...")
train_df['CleanedTweet'] = train_df['OriginalTweet'].apply(preprocess_text)
test_df['CleanedTweet'] = test_df['OriginalTweet'].apply(preprocess_text)

# Binary: the two Negative grades collapse to 0, the two Positive grades to 1.
# Neutral has no side in a Negative-vs-Positive question, so those rows are dropped.
BINARY_MAP = {'Extremely Negative': 0, 'Negative': 0,
              'Positive': 1, 'Extremely Positive': 1}
FIVE_MAP = {'Extremely Negative': 0, 'Negative': 1, 'Neutral': 2,
            'Positive': 3, 'Extremely Positive': 4}


def run(task_name, mapping, class_names):
    """Fit on train, score on the held-out test set. Returns (clf, tfidf, metrics)."""
    y_train_full = train_df['Sentiment'].map(mapping)
    y_test_full = test_df['Sentiment'].map(mapping)
    tr_mask, te_mask = y_train_full.notna(), y_test_full.notna()   # False on dropped Neutral

    X_train_txt = train_df.loc[tr_mask, 'CleanedTweet']
    X_test_txt = test_df.loc[te_mask, 'CleanedTweet']              # from Corona_NLP_test.csv
    y_train = y_train_full[tr_mask].astype(int)
    y_test = y_test_full[te_mask].astype(int)

    tfidf = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.8,
        sublinear_tf=True
    )
    X_train_vec = tfidf.fit_transform(X_train_txt)
    X_test_vec = tfidf.transform(X_test_txt)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, pred)
    macro = f1_score(y_test, pred, average="macro")
    weighted = f1_score(y_test, pred, average="weighted")

    print("\n" + "=" * 70)
    print(f"{task_name}  -  train n={len(y_train)}, held-out test n={len(y_test)}")
    print("=" * 70)
    print("accuracy   :", round(acc, 4))
    print("macro F1   :", round(macro, 4))
    print("weighted F1:", round(weighted, 4))
    print(classification_report(y_test, pred, target_names=class_names, digits=4))
    print(confusion_matrix(y_test, pred))
    return clf, tfidf, (acc, macro, weighted)


# ---- Primary: binary sentiment ----
clf, tfidf, binary_scores = run(
    "BINARY sentiment (Neutral excluded)", BINARY_MAP, ['Negative', 'Positive'])

joblib.dump(clf, 'sentiment_model.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
print("\nShipped model saved to sentiment_model.pkl (binary)")

# ---- Secondary: the same pipeline on the full 5-class problem ----
_, _, five_scores = run(
    "5-CLASS sentiment (context only, not shipped)", FIVE_MAP, list(FIVE_MAP.keys()))

print("\n" + "#" * 70)
print("SUMMARY - held-out Corona_NLP_test.csv")
print("#" * 70)
print(f"{'task':<34}{'accuracy':>10}{'macro F1':>10}{'wtd F1':>10}")
print(f"{'binary (Neutral excluded)':<34}{binary_scores[0]:>10.4f}{binary_scores[1]:>10.4f}{binary_scores[2]:>10.4f}")
print(f"{'5-class':<34}{five_scores[0]:>10.4f}{five_scores[1]:>10.4f}{five_scores[2]:>10.4f}")

# Sample predictions from the shipped binary model
sample_tweets = [
    "Vaccines are saving lives during this pandemic!",
    "I lost my job because of COVID lockdowns",
    "Just another day working from home",
    "The government failed us in pandemic response",
    "COVID test came back positive, feeling awful"
]
sample_preds = clf.predict(tfidf.transform(sample_tweets))
print("\nSample Predictions (binary model):")
for tweet, p in zip(sample_tweets, sample_preds):
    print(f"{tweet[:70]}... -> {['Negative', 'Positive'][p]}")
