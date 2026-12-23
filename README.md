# BBC News Classifier

**Live app:** [Open on Streamlit](https://fa24-bbd-086-final-exam-nlp-3dmbdsnmpfw3escq8dfib7.streamlit.app/)

An NLP project that classifies news text into five categories: business, entertainment, politics, sport and tech.

**Author:** Areeba Hassan (FA24-BBD-086)  
COMSATS University Islamabad, Lahore Campus

## Features
- Classify a headline or full article
- Sample headlines for a quick demo
- Probability for each category
- Named entities found in the text

## Methodology
1. **Preprocessing:** lowercasing, regex cleaning, punctuation removal, tokenization, stop-word removal and lemmatization
2. **Representation:** Bag of Words and TF-IDF
3. **Linguistic analysis:** POS tagging and Named Entity Recognition with spaCy
4. **Classification:** Naive Bayes and Logistic Regression, selected by cross-validation
5. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrix
6. **Deployment:** Streamlit

## Dataset
[BBC Full Text Document Classification](https://www.kaggle.com/shivamkushwaha/bbc-full-text-document-classification) from Kaggle.

## Project Structure
| File | Purpose |
|---|---|
| `bbc_news_nlp_project.ipynb` | Training and evaluation |
| `app.py` | Streamlit application |
| `bbc_classifier.joblib` | Trained model |
| `requirements.txt` | Dependencies |

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
The articles date from 2004-2005, so newer topics may be misclassified. Very short inputs can also give less reliable predictions.
