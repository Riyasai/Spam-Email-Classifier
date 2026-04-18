# 🛡️ SpamShield — AI Spam Email Classifier

A machine learning-powered spam email/SMS classifier built with **Naive Bayes** and **Support Vector Machine (SVM)** algorithms. Features a modern dark-themed web interface for real-time classification.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange?logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-green?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## 📌 Table of Contents

- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Training the Model](#-training-the-model)
- [Running the Web App](#-running-the-web-app)
- [API Reference](#-api-reference)
- [How It Works](#-how-it-works)
- [Model Performance](#-model-performance)
- [Screenshots](#-screenshots)
- [License](#-license)

---

## ✨ Features

- **Dual ML Models** — Multinomial Naive Bayes and Linear SVM classifiers
- **Real-time Classification** — Paste any email/message and get instant spam detection
- **Confidence Scores** — Visual probability breakdown for spam vs ham
- **Text Preprocessing** — URL removal, stemming, stop-word filtering, TF-IDF vectorization
- **Modern Web UI** — Dark-themed glassmorphism design with animations
- **REST API** — JSON-based endpoint for programmatic access
- **Auto Dataset Download** — Automatically fetches the SMS Spam Collection dataset

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Machine Learning** | scikit-learn (Naive Bayes, SVM, TF-IDF) |
| **NLP** | NLTK (tokenization, stemming, stopwords) |
| **Backend** | Flask (Python) |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Data** | Pandas, NumPy |
| **Dataset** | [SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection) (UCI ML Repository) |

---

## 📁 Project Structure

```
spam-email-classifier/
├── app.py                  # Flask web server
├── train_model.py          # Model training script
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
├── data/                   # Dataset (auto-downloaded)
│   └── SMSSpamCollection
├── models/                 # Trained models (auto-generated)
│   ├── tfidf_vectorizer.pkl
│   ├── naive_bayes.pkl
│   └── svm.pkl
├── templates/
│   └── index.html          # Web interface
└── static/
    ├── css/
    │   └── style.css        # Styling
    └── js/
        └── app.js           # Frontend logic
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/spam-email-classifier.git
cd spam-email-classifier
```

### 2. Create a Virtual Environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Training the Model

Train both classifiers on the SMS Spam Collection dataset:

```bash
python train_model.py
```

This will:
1. Download the dataset automatically (~200KB)
2. Preprocess all messages (lowercase, remove URLs, stem, etc.)
3. Vectorize text using TF-IDF (5,000 features, bigrams)
4. Train Naive Bayes and SVM classifiers
5. Print evaluation metrics (accuracy, precision, recall, F1)
6. Save models to the `models/` directory

**Expected output:**

```
✓ Loaded 5,574 messages  |  spam: 747  |  ham: 4,827
⚙  Preprocessing text …
✓ Train: 4,459  |  Test: 1,115

══════════════════════════════════════════════════
  Training Naive Bayes Classifier
══════════════════════════════════════════════════
  Accuracy: 0.9695

══════════════════════════════════════════════════
  Training SVM (LinearSVC) Classifier
══════════════════════════════════════════════════
  Accuracy: 0.9839

✓ Models saved to 'models/'
```

---

## 🌐 Running the Web App

```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 📡 API Reference

### `POST /api/classify`

Classify a message as spam or ham.

**Request:**

```json
{
    "message": "Congratulations! You won a free iPhone!",
    "model": "naive_bayes"
}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `message` | string | *required* | The email/SMS text to classify |
| `model` | string | `naive_bayes` | Model to use: `naive_bayes` or `svm` |

**Response:**

```json
{
    "prediction": "spam",
    "confidence": 99.87,
    "ham_probability": 0.13,
    "spam_probability": 99.87,
    "model_used": "naive_bayes",
    "preprocessed_text": "congratul free iphon"
}
```

### `GET /api/health`

Health check endpoint.

```json
{
    "status": "ok",
    "models_loaded": true
}
```

---

## 🔍 How It Works

### 1. Data Collection
The SMS Spam Collection dataset contains **5,574** SMS messages labeled as `spam` or `ham` (not spam), collected from various research sources.

### 2. Text Preprocessing Pipeline
```
Raw Text → Lowercase → Remove URLs → Remove Emails → Remove Phone Numbers
         → Remove Punctuation → Remove Digits → Remove Stopwords → Porter Stemming
```

### 3. Feature Extraction
**TF-IDF (Term Frequency — Inverse Document Frequency)** converts text into numerical feature vectors:
- Max 5,000 features
- Unigrams + Bigrams
- Captures word importance relative to the corpus

### 4. Classification Models

| Model | Approach | Strengths |
|-------|----------|-----------|
| **Naive Bayes** | Probabilistic (Bayes' theorem) | Fast, works well with small data, interpretable probabilities |
| **SVM (Linear)** | Maximum-margin hyperplane | High accuracy, robust to overfitting, handles high-dimensional data |

### 5. Evaluation
Models are evaluated on a stratified 80/20 train-test split using accuracy, precision, recall, and F1-score.

---

## 📊 Model Performance

| Metric | Naive Bayes | SVM (Linear) |
|--------|-------------|-------------|
| **Accuracy** | ~97% | ~98% |
| **Precision (Spam)** | ~99% | ~99% |
| **Recall (Spam)** | ~87% | ~93% |
| **F1-Score (Spam)** | ~93% | ~96% |

> **Note:** Exact values may vary slightly due to random state. Run `train_model.py` to see your specific results.

---

## 📄 License

This project is licensed under the MIT License. See `LICENSE` for details.

---

## 🙏 Acknowledgments

- **Dataset:** [SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection) by Tiago A. Almeida and José María Gómez Hidalgo
- **Libraries:** scikit-learn, NLTK, Flask, Pandas
- Built as a college project to demonstrate supervised machine learning for text classification
