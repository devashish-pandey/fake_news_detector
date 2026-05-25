# 🔍 Fake News Detector

A beginner-friendly machine learning web app that detects whether a news article is **FAKE** or **REAL** using Natural Language Processing.

---

## ✨ Features

- 📰 Paste any news article and get instant analysis
- 🤖 Logistic Regression model with ~98% accuracy
- 📊 Confidence percentage shown as chart
- ⚠️ Suspicious keyword highlighting
- 📋 Article statistics (word count, characters, sentences)
- 🌙 Modern dark-themed UI

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data handling |
| Scikit-learn | ML model + TF-IDF |
| Streamlit | Web UI |
| Matplotlib | Charts |
| Joblib | Model saving |

---

## 🚀 Setup Instructions

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
cd fake-news-detector
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate # Mac/Linux
```

### 3. Install packages
```bash
pip install -r requirements.txt
```

### 4. Add dataset
Download from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) and place `Fake.csv` and `True.csv` in the `data/` folder.

### 5. Train the model
```bash
python train_model.py
```

### 6. Run the app
```bash
streamlit run app.py
```

---

## 📸 Screenshots

*(Add screenshots here after running the app)*

---

## ⚠️ Disclaimer

This tool is built for educational purposes. Always verify news from multiple trusted sources.