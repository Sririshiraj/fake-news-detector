import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AI Fake News Detector")

st.markdown("""
Detect whether a **news headline is REAL or FAKE** using Artificial Intelligence.
""")

st.divider()

headline = st.text_area("Enter News Headline")

if st.button("Analyze News"):

    if headline == "":
        st.warning("Please enter a headline")

    else:

        vec = vectorizer.transform([headline])

        prediction = model.predict(vec)[0]

        prob = model.predict_proba(vec).max()

        st.subheader("Prediction Result")

        if prediction == "FAKE":

            st.error(f"⚠ Fake News")

        else:

            st.success(f"✅ Real News")

        st.write(f"Confidence: {prob*100:.2f}%")

st.divider()

st.header("How to Identify Fake News")

st.markdown("""
🔎 **Check the Source**  
Make sure the website is trustworthy.

📰 **Look for Supporting Evidence**  
Reliable news provides data and references.

⚠ **Beware of Clickbait Headlines**  
Fake news often uses shocking titles.

📅 **Check the Date**  
Old news can be reshared as new.

👤 **Verify the Author**
Make sure the author is real and credible.
""")

st.divider()

st.header("Batch News Detection")

file = st.file_uploader("Upload CSV File", type=["csv"])

if file:

    df = pd.read_csv(file)

    vec = vectorizer.transform(df["content"])

    df["Prediction"] = model.predict(vec)

    st.write(df)