from flask import Flask, jsonify, request, render_template
from improved_model import predict_with_improved_model, ImprovedNewsClassifier
import pandas as pd
from random import randrange
import os

app = Flask(__name__, static_folder="./public/static",
            template_folder="./public")
app.config['DEBUG'] = True
print("Starting Flask application...")

# Load model once at startup
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'improved_model.pkl')
print(f"Looking for model at: {model_path}")

if os.path.exists(model_path):
    print("Loading existing model...")
    classifier = ImprovedNewsClassifier.load_model(model_path)
    print("Model loaded successfully!")
else:
    print("No existing model found. Training new model...")
    training_data_path = os.path.join('data', 'fake_or_real_news_train.csv')
    print(f"Training data path: {training_data_path}")
    from improved_model import train_improved_model
    classifier = train_improved_model(training_data_path)
    print("Model training completed!")

@app.route("/")
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    print("Received prediction request")
    data = request.json
    print(f"Request data: {data}")
    
    if isinstance(data, str):
        # If data is just a string, use it directly
        combined_text = data
    elif isinstance(data, dict) and 'title' in data and 'text' in data:
        # If data is a dict with title and text, combine them
        combined_text = f"{data['title']} {data['text']}"
    else:
        print("Error: Invalid data format")
        return jsonify({'error': 'Invalid data format. Send either a text string or an object with title and text fields'}), 400
    print(f"Processing combined text of length: {len(combined_text)}")
    
    # Make prediction
    result = predict_with_improved_model(combined_text, classifier)
    print(f"Raw prediction result: {result}")
   
    
    # Convert numeric labels to text
    label_map = {1: 'REAL', 0: 'FAKE'}
    prediction = label_map[result['prediction']]
    

    response = {
        'prediction': prediction,
        'confidence': result['confidence'],
        'original': combined_text,  # Original input text
        'preprocessed': result['processed_text']  # Preprocessed text
    }
    
    return jsonify(response)

@app.route('/random', methods=['GET'])
def random():
    data = pd.read_csv("data/fake_or_real_news_test.csv")
    index = randrange(0, len(data)-1, 1)
    return jsonify({'title': data.loc[index].title, 'text': data.loc[index].text})



# Add a test route for quick verification
@app.route('/test', methods=['GET'])
def test():
    print("Testing model with sample news")
    sample_news = {
        'title': 'Reuters Reports Latest Economic Data',
        'text': 'According to Reuters, the latest economic indicators show steady growth in the manufacturing sector.'
    }
    
    # Make prediction
    combined_text = f"{sample_news['title']} {sample_news['text']}"
    result = predict_with_improved_model(combined_text, classifier)
    
    # Convert numeric labels to text
    label_map = {1: 'REAL', 0: 'FAKE'}
    prediction = label_map[result['prediction']]
    
    response = {
        'sample': sample_news,
        'prediction': prediction,
        'confidence': result['confidence']
    }
    print(f"Test result: {response}")
    return jsonify(response)

# Only for local running
if __name__ == '__main__':
    print("Starting Flask development server...")
    app.run(debug=True)
