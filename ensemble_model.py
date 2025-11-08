import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.voting import VotingClassifier
import re
import pickle
import os

class NewsReliabilityTransformer(BaseEstimator, TransformerMixin):
    """Extract reliability indicators from news text."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.reliable_sources = {
            'reuters', 'associated press', 'ap', 'bloomberg', 'afp', 'bbc',
            'wall street journal', 'wsj', 'new york times', 'washington post',
            'cnn', 'nbc', 'abc', 'cbs', 'npr', 'economist'
        }
        self.reliable_domains = {
            '.gov', '.edu', '.org', 'reuters.com', 'ap.org', 'bloomberg.com',
            'bbc.co.uk', 'wsj.com', 'nytimes.com', 'washingtonpost.com'
        }
    
    def get_reliability_features(self, text):
        if not isinstance(text, str):
            return [0] * 12
        
        text_lower = text.lower()
        features = []
        
        # Source credibility
        features.append(any(source in text_lower for source in self.reliable_sources))
        features.append(any(domain in text_lower for domain in self.reliable_domains))
        
        # Attribution patterns
        features.append(len(re.findall(r'according to|stated by|confirmed by|reported by', text_lower)))
        features.append(len(re.findall(r'sources? say|sources? confirm|officials? say', text_lower)))
        
        # Statistical content
        features.append(len(re.findall(r'\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*percent', text_lower)))
        features.append(len(re.findall(r'\$\s*\d+(?:\.\d+)?(?:\s*(?:million|billion|trillion))?', text_lower)))
        
        # Quotes and expert citations
        features.append(len(re.findall(r'"[^"]*"', text)))
        features.append(len(re.findall(r'(?:professor|dr\.|expert|analyst|researcher|official)\s+[A-Z][a-z]+', text)))
        
        # Date and location specificity
        features.append(len(re.findall(r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:\s*,\s*\d{4})?', text_lower)))
        features.append(len(re.findall(r'in\s+[A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+)?', text)))
        
        # Balanced reporting indicators
        features.append(len(re.findall(r'however|although|despite|while|on the other hand', text_lower)))
        features.append(len(re.findall(r'could|might|may|suggests?|appears?|likely', text_lower)))
        
        return features
    
    def fit(self, X, y=None):
        features = np.array([self.get_reliability_features(text) for text in X])
        self.scaler.fit(features)
        return self
    
    def transform(self, X):
        features = np.array([self.get_reliability_features(text) for text in X])
        return self.scaler.transform(features)

def preprocess_text(text):
    """Enhanced preprocessing preserving news characteristics."""
    if not isinstance(text, str):
        return ""
    
    # Preserve case for proper nouns and organizations
    # Extract quotes before lowercase conversion
    quotes = re.findall(r'"([^"]*)"', text)
    text = re.sub(r'"[^"]*"', ' QUOTE ', text)
    
    # Preserve URLs and sources
    urls = re.findall(r'http\S+|www.\S+', text)
    text = re.sub(r'http\S+|www.\S+', ' URL ', text)
    
    # Convert to lowercase while preserving entities
    words = text.split()
    processed_words = []
    for word in words:
        # Keep uppercase for likely proper nouns/organizations
        if word.istitle() and len(word) > 1:
            processed_words.append(word)
        else:
            processed_words.append(word.lower())
    
    text = ' '.join(processed_words)
    
    # Restore URLs and quotes
    for url in urls:
        text += f' URL-{url}'
    for quote in quotes:
        text += f' QUOTE-{quote}'
    
    # Clean up whitespace
    text = ' '.join(text.split())
    
    return text

def create_ensemble_model():
    """Create an ensemble of classifiers with different strengths."""
    
    # Text vectorization pipeline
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
    
    # Combine features
    feature_union = FeatureUnion([
        ('text_features', text_pipeline),
        ('reliability_features', NewsReliabilityTransformer())
    ])
    
    # Create ensemble of classifiers
    classifiers = [
        ('logistic', LogisticRegression(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            max_iter=500
        )),
        ('rf', RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42
        )),
        ('gb', GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
    
    # Create voting classifier
    ensemble = VotingClassifier(
        estimators=classifiers,
        voting='soft'
    )
    
    # Create final pipeline
    return Pipeline([
        ('features', feature_union),
        ('ensemble', ensemble)
    ])

def train_ensemble_model(training_data_path):
    """Train the ensemble model."""
    print(f"Loading training data from {training_data_path}")
    train_df = pd.read_csv(training_data_path)
    
    print("Processing text data...")
    train_df['combined_text'] = train_df['title'].fillna('') + ' ' + train_df['text'].fillna('')
    train_df['processed_text'] = train_df['combined_text'].apply(preprocess_text)
    
    # Create and train the model
    print("Training ensemble model...")
    pipeline = create_ensemble_model()
    pipeline.fit(train_df['processed_text'], train_df['label'])
    
    print("Saving model...")
    with open('ensemble_pipeline.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    return pipeline

def predict_ensemble(text, pipeline=None):
    """Make predictions using the ensemble model."""
    if pipeline is None:
        with open('ensemble_pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
    
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Make prediction
    prediction = pipeline.predict([processed_text])[0]
    probabilities = pipeline.predict_proba([processed_text])[0]
    confidence = float(max(probabilities))
    
    # Get reliability features
    reliability_transformer = NewsReliabilityTransformer()
    reliability_features = reliability_transformer.get_reliability_features(text)
    
    # Prepare feature explanations
    feature_names = [
        'Trusted Source', 'Trusted Domain', 'Direct Attribution',
        'Source Citations', 'Statistical Content', 'Financial Data',
        'Direct Quotes', 'Expert Citations', 'Date Specificity',
        'Location Specificity', 'Balanced Language', 'Cautious Language'
    ]
    
    reliability_dict = dict(zip(feature_names, reliability_features))
    
    return {
        'prediction': prediction,
        'confidence': confidence,
        'reliability_indicators': reliability_dict,
        'processed_text': processed_text[:200] + '...' if len(processed_text) > 200 else processed_text
    }

if __name__ == '__main__':
    train_ensemble_model('jupyter_project/fake_or_real_news_training_CLEANED.csv')