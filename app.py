import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# LOAD fitted model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

def clean_text(text):
    text = str(text)
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)

st.title("📰 Fake News Detection App")
st.write("Enter a news article below to check whether it is Fake or Real.")

news_input = st.text_area("Paste the news article here:")

if st.button("Predict"):
    if news_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned_news = clean_text(news_input)
        vector = vectorizer.transform([cleaned_news])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("✅ REAL NEWS")
        else:
            st.error("❌ FAKE NEWS")
