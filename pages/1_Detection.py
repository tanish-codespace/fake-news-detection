import streamlit as st
import pickle
from scipy.sparse import hstack

st.title("🔍 Fake News Detection")

@st.cache_resource
def load_model():
    with open("fake_news_model.pkl", "rb") as f:
        return pickle.load(f)

bundle = load_model()
model = bundle['ensemble']
word_tfidf = bundle['word_tfidf']
char_tfidf = bundle['char_tfidf']

def predict_news(text):
    word = word_tfidf.transform([text])
    char = char_tfidf.transform([text])
    combined = hstack([word, char])

    pred = model.predict(combined)[0]
    prob = model.predict_proba(combined).max()

    return pred, prob

user_input = st.text_area("Enter News:", height=200)

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Enter some text")
    else:
        pred, prob = predict_news(user_input)

        if pred == "real":
            st.markdown(f"<div class='result-real'>✅ REAL NEWS</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='result-fake'>🚨 FAKE NEWS</div>", unsafe_allow_html=True)

        st.write(f"Confidence: {prob*100:.2f}%")