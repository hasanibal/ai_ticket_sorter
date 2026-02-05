import joblib
import numpy as np
import os

# Load artifacts once
BASE_DIR = os.path.dirname(__file__)  # src/

vectorizer = joblib.load(os.path.join(BASE_DIR, "../artifacts/tfidf_vectorizer.pkl"))
model = joblib.load(os.path.join(BASE_DIR, "../artifacts/trained_model.pkl"))

def predict_ticket(text: str):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    confidence = np.max(model.predict_proba(text_vec))
    return prediction, confidence

