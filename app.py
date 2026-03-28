import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# -------------------------
# Custom CSS (Dark + Animations)
# -------------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #00f5d4;
    animation: fadeIn 2s ease-in-out;
}

.subtitle {
    text-align: center;
    color: #9aa0a6;
    margin-bottom: 25px;
}

.creator {
    text-align: center;
    font-size: 14px;
    color: #bbbbbb;
    margin-top: 30px;
}

.stTextInput input, .stTextArea textarea {
    background-color: #1c1f26;
    color: white;
    border-radius: 10px;
}

.stButton>button {
    background: linear-gradient(90deg, #00f5d4, #9b5de5);
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #9b5de5, #00f5d4);
}

.result-box {
    text-align: center;
    font-size: 24px;
    padding: 15px;
    border-radius: 12px;
    margin-top: 20px;
    animation: fadeIn 1.5s ease-in-out;
}

.real {
    background-color: #1f7a1f;
}

.fake {
    background-color: #7a1f1f;
}

@keyframes fadeIn {
    from {opacity: 0;}
    to {opacity: 1;}
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Load Model & Vectorizer
# -------------------------
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# -------------------------
# NLTK Setup
# -------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
port_stem = PorterStemmer()

# -------------------------
# Preprocessing Function
# -------------------------
def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [port_stem.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

# -------------------------
# UI
# -------------------------
st.markdown('<div class="main-title">📰 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered system to detect real vs fake news</div>', unsafe_allow_html=True)

title_input = st.text_input("🧾 Enter News Title:")
text_input = st.text_area("📄 Enter Full News Content:", height=200)

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Analyze News"):
    if title_input.strip() != "" or text_input.strip() != "":
        
        # Combine exactly like training
        final_input = title_input + " " + text_input
        
        processed = preprocess(final_input)
        vectorized = vectorizer.transform([processed])
        
        prediction = model.predict(vectorized)
        confidence = model.predict_proba(vectorized)

        if prediction[0] == 0:
            st.markdown(
                f'<div class="result-box real">✅ REAL NEWS<br>Confidence: {round(max(confidence[0])*100,2)}%</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box fake">🚨 FAKE NEWS<br>Confidence: {round(max(confidence[0])*100,2)}%</div>',
                unsafe_allow_html=True
            )
    else:
        st.warning("⚠️ Please enter title or content")

# -------------------------
# Footer
# -------------------------
st.markdown("""
<div class="creator">
Created by <b>Safiullah Nasri</b><br>
Data Scientist
</div>
""", unsafe_allow_html=True)