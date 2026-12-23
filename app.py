import re, string
import joblib, nltk, spacy
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

st.set_page_config(page_title="BBC News Classifier", page_icon="📰", layout="centered")

@st.cache_resource
def load_resources():
    for r in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
              "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        nltk.download(r, quiet=True)
    return (joblib.load("bbc_classifier.joblib"), spacy.load("en_core_web_sm"),
            set(stopwords.words("english")), WordNetLemmatizer())

model, nlp, STOP, lemmatizer = load_resources()
POS_MAP = {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}

# Must match the preprocessing used in training
def preprocess(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in word_tokenize(text) if t not in STOP and len(t) > 2]
    return " ".join(lemmatizer.lemmatize(w, POS_MAP.get(t[0], wordnet.NOUN))
                    for w, t in nltk.pos_tag(tokens))

SAMPLES = {
    "💼 Business": "Central bank raises interest rates as inflation hits company profits",
    "🎬 Entertainment": "Actress wins best performance at the film awards ceremony",
    "🏛️ Politics": "Prime minister faces questions from the opposition in parliament",
    "⚽ Sport": "Striker scores twice to send his team into the cup final",
    "💻 Tech": "New smartphone software protects users from computer viruses",
}
ICONS = {"business": "💼", "entertainment": "🎬", "politics": "🏛️", "sport": "⚽", "tech": "💻"}

st.markdown("""
<style>
.hero {background: linear-gradient(135deg, #0f172a, #1d4ed8); color: white;
       padding: 1.6rem; border-radius: 16px; margin-bottom: 1.2rem; text-align: center;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: .4rem 0 0; opacity: .85;}
.result {border: 2px solid #2563eb; border-radius: 14px; padding: 1rem;
         text-align: center; margin: 1rem 0; font-size: 1.5rem; font-weight: 700;}
.stButton button {border-radius: 999px;}
</style>
<div class="hero"><h1>📰 BBC News Classifier</h1>
<p>Paste a story and find out which desk it belongs to</p></div>
""", unsafe_allow_html=True)

def use_sample(headline):
    st.session_state["news"] = headline

st.caption("Try a sample headline")
cols = st.columns(3)
for i, (label, headline) in enumerate(SAMPLES.items()):
    cols[i % 3].button(label, on_click=use_sample, args=(headline,), use_container_width=True)

text = st.text_area("Your headline or article", key="news", height=180)

if st.button("Classify", type="primary", use_container_width=True):
    clean = preprocess(text)
    if not clean:
        st.warning("Please enter some English text.")
    else:
        probs = pd.Series(model.predict_proba([clean])[0], index=model.classes_)
        best = probs.idxmax()
        st.markdown(f'<div class="result">{ICONS[best]} {best.title()} · {probs.max():.0%}</div>',
                    unsafe_allow_html=True)
        st.bar_chart(probs.sort_values(ascending=False), horizontal=True)

        st.subheader("Named entities")
        doc = nlp(text)
        if doc.ents:
            st.dataframe(pd.DataFrame([(e.text, e.label_) for e in doc.ents],
                                      columns=["Entity", "Label"]),
                         hide_index=True, use_container_width=True)
        else:
            st.write("No entities found.")
            
