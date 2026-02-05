import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from predict import predict_ticket

st.set_page_config(page_title="AI Ticket Sorting App", layout="centered")

st.title("AI Ticket Classification System")
st.write("Automatically categorize customer support tickets")

# ---------------------------
# Single ticket prediction
# ---------------------------
st.header("Single Ticket Prediction")

ticket_text = st.text_area("Enter support ticket text")

if st.button("Predict Category"):
    if ticket_text.strip() == "":
        st.warning("Please enter some text")
    else:
        category, confidence = predict_ticket(ticket_text)
        st.success(f"**Predicted Category:** {category}")
        st.info(f"Confidence: {confidence:.2f}")

# ---------------------------
# Batch prediction
# ---------------------------
st.header("Batch Prediction (CSV Upload)")

uploaded_file = st.file_uploader("Upload CSV with a 'text' column", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "text" not in df.columns:
        st.error("CSV must contain a 'text' column")
    else:
        predictions = []
        confidences = []

        for text in df["text"]:
            pred, conf = predict_ticket(text)
            predictions.append(pred)
            confidences.append(conf)

        df["predicted_category"] = predictions
        df["confidence"] = confidences

        st.dataframe(df)
        st.download_button(
            "Download Predictions",
            df.to_csv(index=False),
            file_name="ticket_predictions.csv"
        )
