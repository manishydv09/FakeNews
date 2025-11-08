import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

# Load training data
print("Loading training data...")
train_df = pd.read_csv('jupyter_project/fake_or_real_news_training_CLEANED.csv')

# Basic text preprocessing
print("Processing text...")
train_df['combined_text'] = train_df['title'].fillna('') + ' ' + train_df['text'].fillna('')
train_df['combined_text'] = train_df['combined_text'].str.lower()

# Analyze class distribution
print("\nClass Distribution:")
print(train_df['label'].value_counts(normalize=True))

# Get most common terms in real vs fake news
vectorizer = CountVectorizer(max_features=50, stop_words='english')

# For real news
real_news = train_df[train_df['label'] == 'REAL']['combined_text']
real_counts = vectorizer.fit_transform(real_news)
real_words = vectorizer.get_feature_names_out()
real_freqs = real_counts.sum(axis=0).A1
real_word_freq = list(zip(real_words, real_freqs))
real_word_freq.sort(key=lambda x: x[1], reverse=True)

print("\nMost common terms in REAL news:")
for word, freq in real_word_freq[:20]:
    print(f"{word}: {freq}")

# For fake news
vectorizer = CountVectorizer(max_features=50, stop_words='english')
fake_news = train_df[train_df['label'] == 'FAKE']['combined_text']
fake_counts = vectorizer.fit_transform(fake_news)
fake_words = vectorizer.get_feature_names_out()
fake_freqs = fake_counts.sum(axis=0).A1
fake_word_freq = list(zip(fake_words, fake_freqs))
fake_word_freq.sort(key=lambda x: x[1], reverse=True)

print("\nMost common terms in FAKE news:")
for word, freq in fake_word_freq[:20]:
    print(f"{word}: {freq}")

# Analyze text length distribution
train_df['text_length'] = train_df['combined_text'].str.len()
print("\nText Length Statistics:")
print("\nREAL news length stats:")
print(train_df[train_df['label'] == 'REAL']['text_length'].describe())
print("\nFAKE news length stats:")
print(train_df[train_df['label'] == 'FAKE']['text_length'].describe())