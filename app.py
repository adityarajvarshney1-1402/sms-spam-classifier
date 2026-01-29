import streamlit as st
import pickle
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# Load model & vectorizer
with open("model/spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("📩 SMS Spam Classifier")

message = st.text_area("Enter SMS message")

if st.button("Predict"):
    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])
    prob = model.predict_proba(vector)[0][1]

    if prob >= 0.35:
        st.error(f"🚨 Spam Message (confidence: {prob:.2f})")
    else:
        st.success(f"✅ Not Spam (confidence: {1 - prob:.2f})")
