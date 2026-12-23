# BBC News Classifier

Multiclass text classification of news articles into business, entertainment, politics, sport and tech.

## What it covers
- Text preprocessing (lowercasing, regex, tokenization, stop-word removal, lemmatization)
- Bag of Words and TF-IDF
- POS tagging and Named Entity Recognition (spaCy)
- Naive Bayes and Logistic Regression, selected by cross-validation
- Evaluation: accuracy, precision, recall, F1, confusion matrix
- Streamlit app

## Dataset
[BBC Full Text Document Classification](https://www.kaggle.com/shivamkushwaha/bbc-full-text-document-classification) (Kaggle). Articles date from 2004-2005, so newer topics may be misclassified.

## Files
- `bbc_news_nlp_project.ipynb`: training and evaluation
- `app.py`: Streamlit app
- `bbc_classifier.joblib`: trained model, produced by the notebook
- `requirements.txt`: dependencies

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
