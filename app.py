import streamlit as st
import pickle
import nltk
import string
import numpy as np
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Load saved vectorizer and model
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("VotingClassifier_model.pkl", "rb"))

# NLTK setup
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Preprocessing function
def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [ps.stem(i) for i in tokens if i.isalnum() and i not in stop_words and i not in string.punctuation]
    return " ".join(tokens)

# Streamlit UI
st.set_page_config(page_title="Spam Classifier", page_icon="📧", layout="centered")

st.title("📧 Spam Email Classifier")
st.write("Paste an email below and let the model decide if it's **Spam** or **Ham**.")

# Input box
input_email = st.text_area("Enter email text here:", height=200)

if st.button("Classify"):
    if input_email.strip() == "":
        st.warning("Please enter some text to classify.")
    else:
        # Preprocess
        transformed = transform_text(input_email)
        vectorized = vectorizer.transform([transformed]).toarray()
        
        # Engineered features
        engineered = np.array([[len(input_email), len(nltk.word_tokenize(input_email)), len(nltk.sent_tokenize(input_email))]])
        vectorized = np.hstack((vectorized, engineered))
        
        # Predict
        prediction = model.predict(vectorized)[0]
        proba = model.predict_proba(vectorized)[0]

        if prediction == 1:
            st.error("🚨 This email is classified as **SPAM**.")
        else:
            st.success("✅ This email is classified as **HAM** (not spam).")

        # Show confidence
        st.write("### Confidence Scores")
        st.progress(int(proba[1]*100))
        st.write(f"Spam Probability: {proba[1]*100:.2f}%")
        st.write(f"Ham Probability: {proba[0]*100:.2f}%")
