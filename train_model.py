# train_model.py
# Run this file ONCE to train and save the model.
# After running, you'll get model.pkl and vectorizer.pkl

import pandas as pd               # For loading and handling CSV data
import numpy as np                # For numerical operations
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text → numbers
from sklearn.linear_model import LogisticRegression           # Our ML model
from sklearn.model_selection import train_test_split          # Splits data into train/test
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib                     # For saving/loading model files
import seaborn as sns             # For drawing the confusion matrix heatmap
import matplotlib.pyplot as plt   # For showing charts
from utils import clean_text      # Our custom cleaning function


# ─────────────────────────────────────────────
# STEP 1: LOAD THE DATASET
# ─────────────────────────────────────────────

print("📂 Loading datasets...")

# Load fake news CSV
fake_df = pd.read_csv('data/Fake.csv')

# Load real news CSV
real_df = pd.read_csv('data/True.csv')

print(f"   Fake news articles loaded: {len(fake_df)}")
print(f"   Real news articles loaded: {len(real_df)}")


# ─────────────────────────────────────────────
# STEP 2: ADD LABELS
# ─────────────────────────────────────────────
# We need to tell the model which articles are fake and which are real.
# 0 = FAKE,  1 = REAL

fake_df['label'] = 0   # Fake news gets label 0
real_df['label'] = 1   # Real news gets label 1


# ─────────────────────────────────────────────
# STEP 3: COMBINE TEXT COLUMNS
# ─────────────────────────────────────────────
# We combine 'title' and 'text' columns into one column called 'content'
# This gives the model more text to learn from.

fake_df['content'] = fake_df['title'] + ' ' + fake_df['text']
real_df['content'] = real_df['title'] + ' ' + real_df['text']


# ─────────────────────────────────────────────
# STEP 4: MERGE BOTH DATASETS
# ─────────────────────────────────────────────

# Keep only the columns we need
df = pd.concat([
    fake_df[['content', 'label']],
    real_df[['content', 'label']]
])

# Shuffle the data so fake and real aren't in separate blocks
# random_state=42 means the shuffle is reproducible (same every run)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n📊 Combined dataset size: {len(df)} articles")
print(f"   Fake: {len(df[df['label'] == 0])}, Real: {len(df[df['label'] == 1])}")


# ─────────────────────────────────────────────
# STEP 5: CLEAN THE TEXT
# ─────────────────────────────────────────────

print("\n🧹 Cleaning text (this may take a minute)...")

# Apply our clean_text() function from utils.py to every article
df['content'] = df['content'].apply(clean_text)

print("   Text cleaning complete!")


# ─────────────────────────────────────────────
# STEP 6: SPLIT INTO TRAINING AND TESTING DATA
# ─────────────────────────────────────────────
# We train the model on 80% of data and test on the remaining 20%

X = df['content']   # X = the news text (input)
y = df['label']     # y = the label (0 or 1) (output we want to predict)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% goes to testing
    random_state=42      # Same split every run
)

print(f"\n📚 Training samples: {len(X_train)}")
print(f"🧪 Testing samples:  {len(X_test)}")


# ─────────────────────────────────────────────
# STEP 7: TF-IDF VECTORIZATION
# ─────────────────────────────────────────────
# 
# TF-IDF = Term Frequency - Inverse Document Frequency
# 
# Simple explanation:
#   Computers can't read words — they only understand numbers.
#   TF-IDF converts each article into a row of numbers.
#   
#   TF  = How often a word appears in THIS article
#   IDF = How rare the word is across ALL articles
#   
#   Common words like 'the', 'is', 'a' get LOW scores (not useful).
#   Rare important words get HIGH scores (very useful for detection).
#
# max_features=5000 means we only track the top 5000 most useful words.
# stop_words='english' automatically ignores common words like 'the', 'and'.

print("\n🔢 Converting text to numbers using TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

# fit_transform: Learn vocabulary from training data AND convert to numbers
X_train_tfidf = vectorizer.fit_transform(X_train)

# transform only: Convert test data using the SAME vocabulary (don't relearn)
X_test_tfidf = vectorizer.transform(X_test)

print("   Vectorization complete!")


# ─────────────────────────────────────────────
# STEP 8: TRAIN LOGISTIC REGRESSION MODEL
# ─────────────────────────────────────────────
#
# Logistic Regression is a simple but powerful classification algorithm.
# Despite its name, it's used for CLASSIFICATION (not regression).
# It learns a boundary between FAKE and REAL based on word patterns.
#
# max_iter=1000: Allow the model enough time to converge (find the best fit)

print("\n🤖 Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("   Training complete!")


# ─────────────────────────────────────────────
# STEP 9: EVALUATE THE MODEL
# ─────────────────────────────────────────────

print("\n📈 Evaluating model performance...")

# Make predictions on test data
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy (percentage of correct predictions)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Detailed classification report
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))

# Confusion matrix (shows true positives, false positives, etc.)
cm = confusion_matrix(y_test, y_pred)

print("\n🔲 Confusion Matrix:")
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,          # Show numbers inside boxes
    fmt='d',             # Format as integers
    cmap='Blues',        # Color scheme
    xticklabels=['FAKE', 'REAL'],
    yticklabels=['FAKE', 'REAL']
)
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')   # Save as image
plt.show()
print("   Confusion matrix saved as 'confusion_matrix.png'")


# ─────────────────────────────────────────────
# STEP 10: SAVE MODEL AND VECTORIZER
# ─────────────────────────────────────────────
# We save both files so app.py can load them later
# without needing to retrain every time.

print("\n💾 Saving model and vectorizer...")

joblib.dump(model, 'model.pkl')           # Save the trained model
joblib.dump(vectorizer, 'vectorizer.pkl') # Save the TF-IDF vectorizer

print("   ✅ model.pkl saved!")
print("   ✅ vectorizer.pkl saved!")
print("\n🎉 Training complete! You can now run: streamlit run app.py")