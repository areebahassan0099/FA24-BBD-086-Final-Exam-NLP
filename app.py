import re, string
import joblib, nltk, spacy
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

st.set_page_config(page_title="BBC News Classifier", page_icon="📰")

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

st.title("📰 BBC News Classifier")
text = st.text_area("Paste a news article or headline", height=200)

if st.button("Classify", type="primary"):
    clean = preprocess(text)
    if not clean:
        st.warning("Please enter some English text.")
    else:
        probs = pd.Series(model.predict_proba([clean])[0], index=model.classes_)
        st.success(f"Predicted category: **{probs.idxmax().title()}** ({probs.max():.0%})")
        st.bar_chart(probs)

        doc = nlp(text)
        st.subheader("Named entities")
        if doc.ents:
            st.dataframe(pd.DataFrame([(e.text, e.label_) for e in doc.ents],
                                      columns=["Entity", "Label"]), hide_index=True)
        else:
            st.write("No entities found.")
