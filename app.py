import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.write("Paste a news headline or article text below and check if it's **Real** or **Fake**.")

# User Input
user_input = st.text_area("Enter News Text Here:", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        # Vectorize input
        vectorized_text = vectorizer.transform([user_input])
        prediction = model.predict(vectorized_text)[0]
        
        if prediction == 1:
            st.success("✅ This news is classified as **REAL**.")
        else:
            st.error("❌ This news is classified as **FAKE**.")
