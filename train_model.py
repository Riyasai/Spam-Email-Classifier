"""
Spam Email Classifier — Model Training Script
================================================
Trains Naive Bayes and SVM classifiers on the SMS Spam Collection dataset.
Downloads the dataset automatically, preprocesses the text, trains both models,
evaluates their performance, and saves them for use by the web app.

Usage:
    python train_model.py
"""

import os
import re
import string
import urllib.request
import zipfile

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ────────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
RANDOM_STATE = 42
TEST_SIZE = 0.2


# ────────────────────────────────────────────────────────────────────
# 1. Download & load dataset
# ────────────────────────────────────────────────────────────────────
def download_dataset():
    """Download the SMS Spam Collection dataset if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "smsspamcollection.zip")
    tsv_path = os.path.join(DATA_DIR, "SMSSpamCollection")

    if os.path.exists(tsv_path):
        print("[OK] Dataset already downloaded.")
        return tsv_path

    print("[>>] Downloading SMS Spam Collection dataset...")
    urllib.request.urlretrieve(DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)
    os.remove(zip_path)
    print("[OK] Dataset downloaded and extracted.")
    return tsv_path


def load_dataset(path: str) -> pd.DataFrame:
    """Load the TSV dataset into a DataFrame."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1",
    )
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    print(f"[OK] Loaded {len(df):,} messages  |  spam: {df['label_num'].sum():,}  |  ham: {(df['label_num'] == 0).sum():,}")
    return df


# --------------------------------------------------------------------
# 2. Text preprocessing
# --------------------------------------------------------------------
def setup_nltk():
    """Download required NLTK data."""
    for resource in ["stopwords", "punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    """Clean and normalize a single message."""
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)
    # Remove phone numbers
    text = re.sub(r"\b\d{10,}\b", "", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove digits
    text = re.sub(r"\d+", "", text)
    # Tokenize & remove stopwords & stem
    stop_words = set(stopwords.words("english"))
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)


# --------------------------------------------------------------------
# 3. Training
# --------------------------------------------------------------------
def train_and_evaluate():
    """Full training pipeline."""
    setup_nltk()

    # Load data
    dataset_path = download_dataset()
    df = load_dataset(dataset_path)

    # Preprocess
    print("\n[..] Preprocessing text...")
    df["clean"] = df["message"].apply(preprocess_text)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label_num"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label_num"],
    )
    print(f"[OK] Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # TF-IDF Vectorizer (shared)
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    results = {}

    # -- Naive Bayes ----------------------------------------------
    print("\n" + "=" * 50)
    print("  Training Naive Bayes Classifier")
    print("=" * 50)
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train_tfidf, y_train)
    nb_preds = nb.predict(X_test_tfidf)
    nb_acc = accuracy_score(y_test, nb_preds)
    results["naive_bayes"] = nb_acc
    print(f"\n  Accuracy: {nb_acc:.4f}")
    print(f"\n{classification_report(y_test, nb_preds, target_names=['Ham', 'Spam'])}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, nb_preds))

    # -- SVM ------------------------------------------------------
    print("\n" + "=" * 50)
    print("  Training SVM (LinearSVC) Classifier")
    print("=" * 50)
    svm = LinearSVC(C=1.0, max_iter=10000, random_state=RANDOM_STATE)
    svm.fit(X_train_tfidf, y_train)
    svm_preds = svm.predict(X_test_tfidf)
    svm_acc = accuracy_score(y_test, svm_preds)
    results["svm"] = svm_acc
    print(f"\n  Accuracy: {svm_acc:.4f}")
    print(f"\n{classification_report(y_test, svm_preds, target_names=['Ham', 'Spam'])}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, svm_preds))

    # -- Save models ----------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(nb, os.path.join(MODEL_DIR, "naive_bayes.pkl"))
    joblib.dump(svm, os.path.join(MODEL_DIR, "svm.pkl"))
    print(f"\n[OK] Models saved to '{MODEL_DIR}/'")

    # -- Summary --------------------------------------------------
    print("\n" + "=" * 50)
    print("  SUMMARY")
    print("=" * 50)
    for name, acc in results.items():
        print(f"  {name:15s}  ->  {acc:.4f}")
    best = max(results, key=results.get)
    print(f"\n  >> Best model: {best} ({results[best]:.4f})")
    print("\n[OK] Training complete! Run `python app.py` to start the web app.")


if __name__ == "__main__":
    train_and_evaluate()
