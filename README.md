# 📰 Fake News Detection using TF-IDF + Logistic Regression

## Overview
A machine learning system that classifies news articles as **FAKE** or **REAL** using **TF-IDF feature extraction** combined with **Logistic Regression**. Includes an interactive CLI prediction mode and a CSV training pipeline.

## ✨ Features
- 🧠 TF-IDF bigram features (50,000 max)
- 📊 Logistic Regression with L2 regularization
- 📈 ROC-AUC, Classification Report, Confusion Matrix logging
- 💾 Model caching (no retraining on restart)
- 🎨 Color-coded CLI output (FAKE = red, REAL = green)
- 🔄 Synthetic dataset auto-generation for demo

## 🛠️ Tech Stack
| Component       | Technology              |
|-----------------|-------------------------|
| Feature Extraction | TF-IDF (Scikit-learn) |
| Classifier      | Logistic Regression     |
| Data Handling   | Pandas                  |
| Language        | Python 3.10+            |

## 📦 Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 How to Run

```bash
# Train and enter interactive mode
python main.py

# Force retrain
python main.py --retrain

# Predict from CLI directly
python main.py --predict "Scientists confirm moon is made of cheese"

# Use real dataset (CSV with 'text' and 'label' columns)
python main.py --data path/to/dataset.csv
```

> 💡 For best results, use the [LIAR dataset](https://huggingface.co/datasets/liar) or [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet).

## 📄 Sample Output
```
Verdict  : FAKE
Confidence: 94.7%
Fake Prob : 94.7%
Real Prob : 5.3%
```

## 🔮 Future Improvements
- [ ] BERT / RoBERTa fine-tuning for higher accuracy
- [ ] Source credibility scoring
- [ ] REST API with Flask
- [ ] Streamlit web interface
- [ ] Real-time news URL analysis
