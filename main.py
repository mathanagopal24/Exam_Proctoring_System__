"""
Fake News Detection using TF-IDF + Logistic Regression
Classifies news articles as Real or Fake with confidence scores.

Author: AI Portfolio Project
Python: 3.10+
"""

import os
import logging
import sys
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/fake_news.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_PATH = Path("models/fake_news_pipeline.pkl")
SAMPLE_DATA_PATH = Path("data/sample_news.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------
def generate_sample_data() -> None:
    """Create a small sample dataset if no real dataset is available."""
    Path("data").mkdir(exist_ok=True)
    if SAMPLE_DATA_PATH.exists():
        return

    fake_articles = [
        "Scientists discover moon is made of cheese after secret NASA mission",
        "Government admits lizard people have been running elections since 1984",
        "5G towers confirmed to spread mind control signals to smartphones",
        "Doctors hiding cure for cancer to keep pharmaceutical profits rising",
        "Aliens built the pyramids, leaked government documents reveal",
        "Drinking bleach daily boosts immune system by 500 percent, study says",
        "World leaders are secretly replaced by robots every four years",
        "New law bans breathing outdoors without special permit by 2025",
        "Scientists prove the Earth is flat using satellite data they hid for years",
        "Vaccines contain microchips that track your every movement worldwide",
    ] * 10

    real_articles = [
        "Federal Reserve raises interest rates by 25 basis points amid inflation concerns",
        "New climate study finds Arctic sea ice at record lows for third consecutive year",
        "Tech giant announces layoffs affecting 8000 employees across global offices",
        "WHO reports significant progress in tuberculosis vaccine clinical trials",
        "NASA's James Webb telescope captures most distant galaxy ever observed",
        "Electric vehicle sales surpass 10 million units globally in 2025",
        "G20 summit concludes with new framework for AI regulation and governance",
        "Researchers develop new antibody treatment showing promise against flu variants",
        "Stock markets rally after positive jobs report beats analyst expectations",
        "International trade agreement signed between 15 Asia-Pacific nations",
    ] * 10

    df = pd.DataFrame({
        "text": fake_articles + real_articles,
        "label": ["FAKE"] * len(fake_articles) + ["REAL"] * len(real_articles),
    }).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    df.to_csv(SAMPLE_DATA_PATH, index=False)
    logger.info("Sample dataset created: %s (%d rows)", SAMPLE_DATA_PATH, len(df))


# ---------------------------------------------------------------------------
# Data Loading & Cleaning
# ---------------------------------------------------------------------------
def load_data(filepath: Path) -> pd.DataFrame:
    """
    Load and validate the news dataset.

    Args:
        filepath: CSV path with 'text' and 'label' columns.

    Returns:
        Cleaned DataFrame.
    """
    df = pd.read_csv(filepath)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required}")

    initial_len = len(df)
    df.dropna(subset=["text", "label"], inplace=True)
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 10]
    df["label"] = df["label"].str.upper().str.strip()
    df = df[df["label"].isin(["REAL", "FAKE"])]

    logger.info("Loaded %d rows (dropped %d invalid).", len(df), initial_len - len(df))
    return df


# ---------------------------------------------------------------------------
# Model Training
# ---------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    """Build the TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ])


def train(df: pd.DataFrame) -> Pipeline:
    """
    Train the fake news detection model.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Trained sklearn Pipeline.
    """
    X = df["text"]
    y = (df["label"] == "FAKE").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    logger.info("Training on %d samples, evaluating on %d samples.", len(X_train), len(X_test))
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    logger.info("Accuracy: %.4f | ROC-AUC: %.4f", accuracy, auc)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]))

    return pipeline


def save_model(pipeline: Pipeline) -> None:
    """Persist the trained pipeline to disk."""
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Model saved: %s", MODEL_PATH)


def load_model() -> Optional[Pipeline]:
    """Load a previously trained pipeline."""
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    logger.info("Model loaded from: %s", MODEL_PATH)
    return pipeline


# ---------------------------------------------------------------------------
# Prediction Interface
# ---------------------------------------------------------------------------
def predict(pipeline: Pipeline, text: str) -> dict:
    """
    Predict whether a given news text is FAKE or REAL.

    Args:
        pipeline: Trained sklearn Pipeline.
        text: News article text.

    Returns:
        Dict with label, confidence, and probability.
    """
    prob_fake = pipeline.predict_proba([text])[0][1]
    label = "FAKE" if prob_fake >= 0.5 else "REAL"
    confidence = prob_fake if label == "FAKE" else 1 - prob_fake

    return {
        "label": label,
        "confidence": round(float(confidence) * 100, 2),
        "fake_probability": round(float(prob_fake) * 100, 2),
        "real_probability": round((1 - float(prob_fake)) * 100, 2),
    }


def interactive_predict(pipeline: Pipeline) -> None:
    """Run an interactive CLI loop for single article predictions."""
    logger.info("Entering interactive prediction mode. Type 'quit' to exit.")
    print("\n" + "=" * 60)
    print("  Fake News Detector — Enter news text to classify")
    print("=" * 60)

    while True:
        text = input("\nEnter news text (or 'quit'): ").strip()
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            print("Please enter some text.")
            continue
        result = predict(pipeline, text)
        label_color = "\033[91m" if result["label"] == "FAKE" else "\033[92m"
        reset = "\033[0m"
        print(f"\n  Verdict  : {label_color}{result['label']}{reset}")
        print(f"  Confidence: {result['confidence']}%")
        print(f"  Fake Prob : {result['fake_probability']}%")
        print(f"  Real Prob : {result['real_probability']}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Entry point."""
    import argparse

    Path("logs").mkdir(exist_ok=True)

    parser = argparse.ArgumentParser(description="Fake News Detection System")
    parser.add_argument("--data", type=str, default=str(SAMPLE_DATA_PATH), help="Path to CSV dataset.")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining.")
    parser.add_argument("--predict", type=str, default=None,
                        help="Predict a single news article directly from CLI.")
    args = parser.parse_args()

    generate_sample_data()

    pipeline = None
    if not args.retrain:
        pipeline = load_model()

    if pipeline is None:
        df = load_data(Path(args.data))
        pipeline = train(df)
        save_model(pipeline)

    if args.predict:
        result = predict(pipeline, args.predict)
        print(f"\nVerdict: {result['label']} (Confidence: {result['confidence']}%)")
    else:
        interactive_predict(pipeline)


if __name__ == "__main__":
    main()
