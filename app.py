"""
Spam Email Classifier — Flask Web Application
================================================
Serves a web interface for classifying emails/messages as spam or ham.
Loads pre-trained Naive Bayes and SVM models and exposes a REST API.

Usage:
    python app.py
"""

import os
import re
import string

import joblib
import nltk
from flask import Flask, jsonify, render_template, request
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ────────────────────────────────────────────────────────────────────
# App setup
# ────────────────────────────────────────────────────────────────────
app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
stemmer = PorterStemmer()

# NLTK data
for resource in ["stopwords", "punkt", "punkt_tab"]:
    try:
        nltk.data.find(
            f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}"
        )
    except LookupError:
        nltk.download(resource, quiet=True)


# ────────────────────────────────────────────────────────────────────
# Load models
# ────────────────────────────────────────────────────────────────────
def load_models():
    """Load saved models and vectorizer."""
    models = {}
    try:
        models["tfidf"] = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
        models["naive_bayes"] = joblib.load(os.path.join(MODEL_DIR, "naive_bayes.pkl"))
        models["svm"] = joblib.load(os.path.join(MODEL_DIR, "svm.pkl"))
        print("[OK] Models loaded successfully.")
    except FileNotFoundError:
        print("[!!] Models not found. Please run `python train_model.py` first.")
    return models


models = load_models()


# ────────────────────────────────────────────────────────────────────
# Text preprocessing (same as training)
# ────────────────────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Clean and normalize input text."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\b\d{10,}\b", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    stop_words = set(stopwords.words("english"))
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)


# ────────────────────────────────────────────────────────────────────
# Routes
# ────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    """Serve the web interface."""
    return render_template("index.html")


@app.route("/api/classify", methods=["POST"])
def classify():
    """Classify a message as spam or ham."""
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400

    message = data["message"].strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    model_type = data.get("model", "naive_bayes")

    if "tfidf" not in models:
        return jsonify({"error": "Models not loaded. Run train_model.py first."}), 500

    # Preprocess & vectorize
    cleaned = preprocess_text(message)
    features = models["tfidf"].transform([cleaned])

    # Classify
    classifier = models.get(model_type)
    if classifier is None:
        return jsonify({"error": f"Unknown model: {model_type}"}), 400

    prediction = classifier.predict(features)[0]

    # Get confidence scores
    if model_type == "naive_bayes":
        probabilities = classifier.predict_proba(features)[0]
        confidence = float(max(probabilities))
        ham_prob = float(probabilities[0])
        spam_prob = float(probabilities[1])
    else:
        # SVM uses decision function
        decision = classifier.decision_function(features)[0]
        # Convert decision function to pseudo-probability via sigmoid
        import numpy as np
        prob = 1 / (1 + np.exp(-decision))
        confidence = float(max(prob, 1 - prob))
        ham_prob = float(1 - prob)
        spam_prob = float(prob)

    result = {
        "prediction": "spam" if prediction == 1 else "ham",
        "confidence": round(confidence * 100, 2),
        "ham_probability": round(ham_prob * 100, 2),
        "spam_probability": round(spam_prob * 100, 2),
        "model_used": model_type,
        "preprocessed_text": cleaned,
    }
    return jsonify(result)


@app.route("/api/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "models_loaded": "tfidf" in models,
    })


# ────────────────────────────────────────────────────────────────────
# Run
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
