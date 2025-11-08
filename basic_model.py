import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import re
import pickle
import os

def basic_preprocess(text):
    """Basic preprocessing that preserves important features of news articles."""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Replace special characters while preserving numbers and basic punctuation
    text = re.sub(r'[^a-z0-9\s.,!?%-]', ' ', text)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text

def create_pipeline():
    """Create a basic prediction pipeline."""
    return Pipeline([
        ('vectorizer', CountVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english'
        )),
        ('tfidf', TfidfTransformer()),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            random_state=42
        ))
    ])

def train_model(training_data_path):
    """Train the model on the given data."""
    print(f"Loading training data from {training_data_path}")
    train_df = pd.read_csv(training_data_path)
    
    print("Processing text data...")
    train_df['combined_text'] = train_df['title'].fillna('') + ' ' + train_df['text'].fillna('')
    train_df['processed_text'] = train_df['combined_text'].apply(basic_preprocess)
    
    print("Training model...")
    pipeline = create_pipeline()
    pipeline.fit(train_df['processed_text'], train_df['label'])
    
    print("Saving model...")
    with open('basic_pipeline.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    return pipeline

def predict(text, pipeline=None):
    """Make a prediction using the model."""
    if pipeline is None:
        with open('basic_pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
    
    # Preprocess input text
    processed_text = basic_preprocess(text)
    
    # Make prediction
    prediction = pipeline.predict([processed_text])[0]
    probabilities = pipeline.predict_proba([processed_text])[0]
    
    return {
        'prediction': prediction,
        'confidence': float(max(probabilities)),
        'processed_text': processed_text
    }

if __name__ == '__main__':
    train_model('jupyter_project/fake_or_real_news_training_CLEANED.csv')