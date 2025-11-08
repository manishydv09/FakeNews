import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
import re
import pickle
import os
import nltk
# Download required NLTK data at startup
# Initialize NLTK resources
print('Initializing NLTK resources...')
for package in ['punkt', 'averaged_perceptron_tagger']:
    try:
        nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'taggers/{package}')
        print(f'Found existing {package} data')
    except LookupError:
        print(f'Downloading {package}...')
        nltk.download(package, quiet=True)
        print(f'Successfully downloaded {package}')
print('NLTK initialization complete')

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

def preprocess_text(text, return_pos_tagged=False):
    """Enhanced preprocessing preserving news characteristics."""
    if not isinstance(text, str):
        return "" if not return_pos_tagged else ("", "")
    
    # POS tagging
    pos_tagged_text = ""
    if return_pos_tagged:
        try:
            # Ensure NLTK resources are available
            resources_needed = ['punkt', 'averaged_perceptron_tagger']
            for resource in resources_needed:
                try:
                    if resource == 'punkt':
                        nltk.data.find('tokenizers/punkt')
                    else:
                        nltk.data.find(f'taggers/{resource}')
                except LookupError:
                    print(f'Downloading {resource}...')
                    nltk.download(resource, quiet=True)
                    print(f'Downloaded {resource} successfully')
            
            # Perform POS tagging
            print('Tokenizing text...')
            tokens = nltk.word_tokenize(text)
            print(f'Tokenized {len(tokens)} words')
            
            print('Performing POS tagging...')
            pos_tags = nltk.pos_tag(tokens)
            print('POS tagging completed')
            
            # Create POS tagged text with word/TAG format
            pos_tagged_text = ' '.join(f'{word}/{tag}' for word, tag in pos_tags)
            print(f'Generated POS-tagged text of length {len(pos_tagged_text)}')
        except Exception as e:
            print(f'Error in POS tagging: {str(e)}')
            pos_tagged_text = ""
    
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
    
    if return_pos_tagged:
        return text, pos_tagged_text
    return text

class ImprovedNewsClassifier:
    def __init__(self):
        self.model = Pipeline([
            ('features', FeatureUnion([
                ('text_features', Pipeline([
                    ('vectorizer', CountVectorizer(preprocessor=preprocess_text,
                                                 stop_words='english',
                                                 min_df=2,
                                                 ngram_range=(1, 2),
                                                 max_features=5000)),
                    ('tfidf', TfidfTransformer(norm='l2'))
                ])),
                ('reliability_features', NewsReliabilityTransformer())
            ])),
            ('classifier', RandomForestClassifier(n_estimators=200,
                                                max_depth=30,
                                                min_samples_split=10,
                                                class_weight='balanced',
                                                random_state=42))
        ])
    
    def train(self, X, y):
        """Train the model with the provided training data."""
        self.model.fit(X, y)
    
    def predict(self, X):
        """Make predictions on the provided data."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities for the provided data."""
        return self.model.predict_proba(X)
    
    def save_model(self, filepath):
        """Save the trained model to a file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
    
    @classmethod
    def load_model(cls, filepath):
        """Load a trained model from a file."""
        instance = cls()
        with open(filepath, 'rb') as f:
            instance.model = pickle.load(f)
        return instance

def train_improved_model(training_data_path):
    """Train an improved model on the given data."""
    # Load training data
    train_df = pd.read_csv(training_data_path)
    
    # Drop rows with missing text
    train_df = train_df.dropna(subset=['text', 'title'])
    
    # Combine title and text with proper spacing
    train_df['combined_text'] = train_df['title'] + ' ' + train_df['text']
    
    # Enhanced label assignment based on comprehensive text analysis
    def analyze_text_reliability(text):
        text = text.lower()
        
        # Credibility indicators
        credible_sources = ['reuters', 'associated press', 'ap', 'afp', 'bbc', 
                          'nyt', 'washington post', 'wsj', 'bloomberg']
        academic_sources = ['.edu', 'university', 'professor', 'researcher', 'study']
        official_sources = ['.gov', 'official', 'department of', 'ministry of']
        
        # Statistical and factual content
        fact_patterns = ['according to', 'reported by', 'states that', 'confirms that',
                        'research shows', 'data indicates', 'survey finds']
        stats_patterns = [r'\d+%', r'\$\d+', r'\d+ percent', 'increased by', 'decreased by']
        
        # Sensationalism and clickbait patterns
        clickbait_patterns = ['you won\'t believe', 'shocking truth', 'mind-blowing',
                            'unbelievable', '!!', 'shocking', 'conspiracy']
        
        # Calculate credibility score with more balanced weights
        credibility_score = (
            sum(text.count(source) * 2.5 for source in credible_sources) +  # Further increased trusted source weight
            sum(text.count(source) * 1.5 for source in academic_sources) +  # Increased academic weight
            sum(text.count(source) * 1.5 for source in official_sources) +  # Increased official weight
            sum(text.count(pattern) * 1.2 for pattern in fact_patterns) +   # Increased fact pattern weight
            sum(len(re.findall(pattern, text)) * 1.0 for pattern in stats_patterns) +  # Balanced stats weight
            sum(text.count(pattern) * 3.5 for pattern in clickbait_patterns) * -1  # Slightly reduced clickbait penalty
        )
        
        # Enhanced writing style analysis with stronger penalties
        writing_score = (
            text.count('"') * 0.8 +  # Moderate weight for quotes
            text.count('study') * 1.2 +  # Increased weight for academic terms
            text.count('evidence') * 1.2 +
            text.count('data') * 1.2 +
            text.count('according to') * 1.0 +  # Added weight for attribution
            text.count('confirms') * 0.8 +
            text.count('!!!') * -5.0 +  # Stronger penalty for multiple exclamations
            text.count('???') * -5.0 +   # Stronger penalty for multiple question marks
            sum(1 for word in text.split() if word.isupper()) * -1.5 +  # Stronger CAPS penalty
            text.count('!') * -1.0 +  # Stronger penalty for exclamation marks
            len(re.findall(r'\b(BREAKING|EXCLUSIVE|SHOCKING|MUST SEE|UNBELIEVABLE)\b', text.upper())) * -3.0  # Stronger sensational penalty
        )
        
        total_score = credibility_score + writing_score
        
        # More sophisticated and stricter threshold
        base_threshold = len(text.split()) * 0.015  # Adjusted base threshold
        
        # Additional threshold based on text characteristics
        threshold_modifier = (
            2.5 if len(text.split()) < 50 else  # Even stricter for very short texts
            2.0 if len(text.split()) < 100 else  # Stricter for short texts
            1.5 if len(text.split()) < 200 else  # Added medium-length threshold
            1.0  # Normal threshold for longer texts
        )
        
        final_threshold = base_threshold * threshold_modifier
        return 1 if total_score > final_threshold else 0
    
    # Assign initial labels
    train_df['label'] = train_df['combined_text'].apply(analyze_text_reliability)
    
    # Handle class imbalance
    class_counts = train_df['label'].value_counts()
    min_class_size = min(class_counts)
    
    # Balanced dataset creation
    balanced_df = pd.concat([
        train_df[train_df['label'] == 0].sample(min_class_size, random_state=42),
        train_df[train_df['label'] == 1].sample(min_class_size, random_state=42)
    ])
    
    print(f"Training on {len(balanced_df)} balanced articles")
    print(f"Label distribution: {balanced_df['label'].value_counts().to_dict()}")
    
    # Create and train model with balanced dataset
    classifier = ImprovedNewsClassifier()
    classifier.train(balanced_df['combined_text'], balanced_df['label'])
    
    # Save the model
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'improved_model.pkl')
    classifier.save_model(model_path)
    
    return classifier

def predict_with_improved_model(text, model=None):
    """Make a prediction using the improved model."""
    if model is None:
        # Load saved model
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'improved_model.pkl')
        model = ImprovedNewsClassifier.load_model(model_path)
    
    # Preprocess text and get POS tagged version
    print('Starting text preprocessing...')
    try:
        processed_text, pos_tagged_text = preprocess_text(text, return_pos_tagged=True)
        print(f'Preprocessing complete. POS-tagged text: {pos_tagged_text[:200]}...')
        if not pos_tagged_text:
            print('Warning: POS-tagged text is empty')
    except Exception as e:
        print(f'Error during preprocessing: {str(e)}')
        processed_text = text
        pos_tagged_text = ''
    
    # Make prediction
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    
    return {
        'prediction': prediction,
        'confidence': float(max(probabilities)),
        'processed_text': processed_text,
        'pos_tagged_text': pos_tagged_text
    }

if __name__ == '__main__':
    # Train model if needed
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'improved_model.pkl')
    if not os.path.exists(model_path):
        train_improved_model('fake_or_real_news_training_CLEANED.csv')