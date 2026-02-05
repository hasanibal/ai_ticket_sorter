import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------
# Load dataset
# ---------------------------
print("Training started")

df = pd.read_csv("data/tickets.csv")

# Basic cleaning
df.dropna(inplace=True)

X = df["text"]
y = df["category"]

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# TF-IDF Vectorizer
# ---------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True,
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------------------------
# Train model
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ---------------------------
# Evaluation
# ---------------------------
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

# ---------------------------
# Save artifacts
# ---------------------------
joblib.dump(vectorizer, "artifacts/tfidf_vectorizer.pkl")
joblib.dump(model, "artifacts/trained_model.pkl")

metrics = {
    "accuracy": accuracy
}

with open("artifacts/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open("artifacts/report.txt", "w") as f:
    f.write(report)

# ---------------------------
# Confusion Matrix Plot
# ---------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=model.classes_,
            yticklabels=model.classes_,
            cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("artifacts/confusion_matrix.png")
plt.close()

print("Training complete!")
print(f"Accuracy: {accuracy:.2f}")
