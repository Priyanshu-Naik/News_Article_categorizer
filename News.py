import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from datasets import load_dataset

dataset = load_dataset("SetFit/bbc-news")
df = dataset["train"].to_pandas()
label_mapping = df[['label', 'label_text']].drop_duplicates().set_index('label')['label_text'].to_dict()

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word.isalpha()]
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['preprocessed_text'] = df['text'].apply(preprocess_text)
# print(df['preprocessed_text'].head())

bow_vectorizer = CountVectorizer()
X_bow = bow_vectorizer.fit_transform(df['preprocessed_text'])

tfidf_vectorizer = TfidfVectorizer()
X_tfidf = tfidf_vectorizer.fit_transform(df['preprocessed_text'])

x_train_bow, x_test_bow, y_train, y_test = train_test_split(X_bow, df['label'], test_size=0.2, random_state=42)

model_bow = MultinomialNB()
model_bow.fit(x_train_bow, y_train)
y_pred_bow = model_bow.predict(x_test_bow)
print("BoW Model Classification Report:")
print(classification_report(y_test, y_pred_bow))

x_train_tfidf, x_test_tfidf, _, _ = train_test_split(X_tfidf, df['label'], test_size=0.2, random_state=42)

model_tfidf = MultinomialNB()
model_tfidf.fit(x_train_tfidf, y_train)
y_pred_tfidf = model_tfidf.predict(x_test_tfidf)
print("TF-IDF Model Classification Report:")
print(classification_report(y_test, y_pred_tfidf))
print("BoW and TF-IDF models have been trained and evaluated.")

custom_text1 = "Artificial intelligence is revolutionizing the tech industry, with companies racing to develop the next big innovation."

processed_custom_text1 = preprocess_text(custom_text1)
custom_bow = bow_vectorizer.transform([processed_custom_text1])
custom_tfidf = tfidf_vectorizer.transform([processed_custom_text1])
pred_bow_custom1 = model_bow.predict(custom_bow)
pred_tfidf_custom1 = model_tfidf.predict(custom_tfidf)
print(f"Custom Text 1 Prediction (BoW): {label_mapping[pred_bow_custom1[0]]}")
print(f"Custom Text 1 Prediction (TF-IDF): {label_mapping[pred_tfidf_custom1[0]]}")