import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
import re
import pickle
import os

def preprocess_text(text):
    """Enhanced preprocessing that better preserves real news characteristics."""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase while preserving specific patterns
    text = text.lower()
    
    # Extract and preserve quotes with their content
    quotes = re.findall(r'"([^"]*)"', text)
    text = re.sub(r'"[^"]*"', ' QUOTE ', text)
    
    # Replace URLs and emails with tokens
    text = re.sub(r'http\S+|www.\S+', 'URL', text)
    text = re.sub(r'\S+@\S+', 'EMAIL', text)
    
    # Preserve news source attributions
    text = re.sub(r'according to ([^,.]+)', 'SOURCE-\\1', text)
    text = re.sub(r'(reported|stated|announced|confirmed|said) by ([^,.]+)', 'SOURCE-\\2', text)
    
    # Preserve percentages, currency, and numbers with context
    text = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'\\1percent', text)
    text = re.sub(r'(\$\s*\d+(?:\.\d+)?(?:\s*(?:million|billion|trillion))?)', r'MONEY-\\1', text)
    text = re.sub(r'(\d+(?:\.\d+)?)\s*(million|billion|trillion)', r'NUMBER-\\1-\\2', text)
    
    # Normalize spaces
    text = ' '.join(text.split())
    
    # Reinsert quotes with QUOTE prefix
    for quote in quotes:
        text += f' QUOTE-{quote}'
    
    return text

class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract numerical features from text."""
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def extract_features(self, text):
        if not isinstance(text, str):
            return [0] * 8
        
        text_lower = text.lower()
        features = []
        
        # Length features
        features.append(len(text))
        features.append(len(text.split()))
        
        # Statistical features
        features.append(len(re.findall(r'\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*percent', text_lower)))
        features.append(len(re.findall(r'\$\s*\d+(?:\.\d+)?(?:\s*(?:million|billion|trillion))?', text_lower)))
        
        # Source and quote features
        features.append(len(re.findall(r'according to|reported by|said|stated|announced|confirmed', text_lower)))
        features.append(len(re.findall(r'"[^"]*"', text)))
        
        # Date and time references
        features.append(len(re.findall(r'\d{4}|\d{1,2}/\d{1,2}|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b', text_lower)))
        
        # Organization references
        features.append(len(re.findall(r'\b(?:inc\.|corp\.|ltd\.|association|department|committee|agency)\b', text_lower)))
        
        return features
    
    def fit(self, X, y=None):
        features = np.array([self.extract_features(text) for text in X])
        self.scaler.fit(features)
        return self
    
    def transform(self, X):
        features = np.array([self.extract_features(text) for text in X])
        return self.scaler.transform(features)

def train_final_model(training_data_path):
    """Train an enhanced model that combines text and numerical features."""
    print(f"Loading training data from {training_data_path}")
    train_df = pd.read_csv(training_data_path)
    
    print("Processing text data...")
    train_df['combined_text'] = train_df['title'].fillna('') + ' ' + train_df['text'].fillna('')
    train_df['processed_text'] = train_df['combined_text'].apply(preprocess_text)
    
    # Create feature processing pipelines
    text_pipeline = Pipeline([
        ('vectorizer', CountVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words='english'
        )),
        ('tfidf', TfidfTransformer(
            norm='l2',
            sublinear_tf=True
        ))
    ])
    
    # Combine features using FeatureUnion
    feature_union = FeatureUnion([
        ('text_features', text_pipeline),
        ('numerical_features', TextFeatureExtractor())
    ])
    
    # Create and train the pipeline
    print("Training model...")
    pipeline = Pipeline([
        ('features', feature_union),
        ('classifier', LogisticRegression(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            max_iter=500
        ))
    ])
    
    # Train the model
    pipeline.fit(train_df['processed_text'], train_df['label'])
    
    print("Saving model...")
    with open('enhanced_pipeline.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    return pipeline

def predict_final(text, pipeline=None):
    """Make predictions using the enhanced model."""
    if pipeline is None:
        with open('enhanced_pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
    
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Make prediction
    prediction = pipeline.predict([processed_text])[0]
    probabilities = pipeline.predict_proba([processed_text])[0]
    confidence = float(max(probabilities))
    
    # Extract features for explanation
    feature_extractor = TextFeatureExtractor()
    features = feature_extractor.extract_features(text)
    
    # Prepare feature explanations
    feature_names = [
        'Text Length', 'Word Count', 'Percentage References',
        'Currency References', 'Source Citations', 'Quote Count',
        'Date References', 'Organization References'
    ]
    feature_dict = dict(zip(feature_names, features))
    
    return {
        'prediction': prediction,
        'confidence': confidence,
        'features': feature_dict,
        'processed_text': processed_text
    }

if __name__ == '__main__':
    train_final_model('jupyter_project/fake_or_real_news_training_CLEANED.csv')