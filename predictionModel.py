# preprocessing
import timeit
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.corpus import wordnet
import _pickle as pickle
import pickle 
import string
import os
import nltk
import pandas as pd
nltk.data.path.append('./nltk_data')

start = timeit.default_timer()

# Prefer the jupyter_project pipeline if it exists (it was created during notebook work),
# otherwise fall back to the pipeline in pickle/
pipeline_paths = [
    'jupyter_project/pipeline.pkl',
    'pickle/pipeline.pkl'
]
pipeline = None
for p in pipeline_paths:
    if os.path.exists(p):
        with open(p, 'rb') as f:
            pipeline = pickle.load(f)
        stop = timeit.default_timer()
        print('=> Pickle Loaded from:', p, 'in', stop - start)
        break
if pipeline is None:
    raise FileNotFoundError('No pipeline pickle found in expected locations')

# If the pipeline's tfidf transformer isn't fitted (no idf_), rebuild a pipeline
# that uses TfidfVectorizer initialized with the CountVectorizer vocabulary.
try:
    tfidf_step = pipeline.named_steps.get('tfidf')
except Exception:
    tfidf_step = None

if tfidf_step is not None and not hasattr(tfidf_step, 'idf_'):
    # Attempt to rebuild a working pipeline
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfTransformer

        vec = pipeline.named_steps.get('trigram_vectorizer')
        clf = pipeline.named_steps.get('clf')

        if vec is not None and clf is not None:
            # Try to fit the tfidf transformer using available training data
            train_paths = [
                'jupyter_project/fake_or_real_news_training_CLEANED.csv',
                'jupyter_project/fake_or_real_news_training.csv',
                'fake_or_real_news_training_CLEANED.csv',
                'fake_or_real_news_training.csv'
            ]
            train_path = None
            for tp in train_paths:
                if os.path.exists(tp):
                    train_path = tp
                    break

            if train_path is not None:
                try:
                    df = pd.read_csv(train_path)
                    texts = (df.get('title', '').fillna('') + ' ' + df.get('text', '').fillna('')).tolist()
                    # Transform texts to counts using existing CountVectorizer
                    counts = vec.transform(texts)
                    # Fit the existing tfidf transformer (or create a new one) on counts
                    tfidf_obj = tfidf_step if tfidf_step is not None else TfidfTransformer()
                    tfidf_obj.fit(counts)
                    # Rebuild pipeline to use vec -> tfidf_obj -> clf
                    pipeline = Pipeline([('trigram_vectorizer', vec), ('tfidf', tfidf_obj), ('clf', clf)])
                    print('=> Fitted tfidf transformer using training data at', train_path)
                except Exception as e:
                    print('Could not fit tfidf from training data:', e)
            else:
                # As a last resort, create an unfitted TfidfVectorizer with the vocabulary
                tv = TfidfVectorizer(vocabulary=getattr(vec, 'vocabulary_', None), lowercase=False,
                                     ngram_range=getattr(vec, 'ngram_range', (1, 1)), analyzer=getattr(vec, 'analyzer', 'word'))
                pipeline = Pipeline([('tfidfvec', tv), ('clf', clf)])
                print('=> Rebuilt pipeline using TfidfVectorizer with existing vocabulary (idf will be default)')
    except Exception as e:
        print('Could not rebuild pipeline:', e)

       
class PredictionModel:
    output = {}

    # constructor
    def __init__(self, text):
        self.output['original'] = text

    def predict(self):

        self.preprocess()
        self.pos_tag_words()

        # Merge text
        clean_and_pos_tagged_text = self.output['preprocessed'] + \
            ' ' + self.output['pos_tagged']

        self.output['prediction'] = 'FAKE' if pipeline.predict(
            [clean_and_pos_tagged_text])[0] == 0 else 'REAL'

        return self.output

    # Helper methods
    def preprocess(self):
        # lowercase the text
        text = self.output['original'].lower()

        # remove the words counting just one letter
        text = [t for t in text.split(" ") if len(t) > 1]

        # remove the words that contain numbers
        text = [word for word in text if not any(c.isdigit() for c in word)]

        # tokenize the text and remove puncutation
        text = [word.strip(string.punctuation) for word in text]

        # remove all stop words
        stop = stopwords.words('english')
        text = [x for x in text if x not in stop]

        # remove tokens that are empty
        text = [t for t in text if len(t) > 0]

        # pos tag the text (fallback to naive tags if tagger fails to load)
        try:
            pos_tags = pos_tag(text)
        except Exception:
            # If the NLTK perceptron tagger cannot be loaded (e.g. mismatched format),
            # fall back to assigning a generic noun tag so lemmatizer still works.
            pos_tags = [(t, 'NN') for t in text]

        # lemmatize the text
        text = [WordNetLemmatizer().lemmatize(t[0], self.get_wordnet_pos(t[1]))
                for t in pos_tags]

        # join all
        self.output['preprocessed'] = " ".join(text)

    def get_wordnet_pos(self, pos_tag):
        if pos_tag.startswith('J'):
            return wordnet.ADJ
        elif pos_tag.startswith('V'):
            return wordnet.VERB
        elif pos_tag.startswith('N'):
            return wordnet.NOUN
        elif pos_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    def pos_tag_words(self):
        # Tokenize using a simple whitespace split to avoid requiring punkt
        tokens = self.output.get('preprocessed', '').split()

        # Try to use NLTK pos_tag on the token list; if it fails, fall back to naive NN tags
        try:
            pos_text = nltk.pos_tag(tokens)
        except Exception:
            pos_text = [(w, 'NN') for w in tokens]

        self.output['pos_tagged'] = " ".join([pos + "-" + word for word, pos in pos_text])