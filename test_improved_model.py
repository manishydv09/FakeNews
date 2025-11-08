import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from improved_model import train_improved_model, predict_with_improved_model
import os

# Label mapping constants
LABEL_MAP = {'REAL': 1, 'FAKE': 0}
REVERSE_LABEL_MAP = {1: 'REAL', 0: 'FAKE'}

def evaluate_model():
    """Evaluate the improved model on test data."""
    # Train model on training data
    training_data_path = os.path.join('data', 'fake_or_real_news_train.csv')
    print("Training improved model...")
    classifier = train_improved_model(training_data_path)
    
    # Test with representative examples
    print("\nTesting with representative examples...")
    test_texts = [
        # Real news examples
        {
            "text": "U.S. Consumer Confidence Falls to 106.1 in September. The Conference Board reports that consumer confidence dropped as Americans grew more concerned about the state of the job market and higher interest rates.",
            "expected": 1  # REAL
        },
        {
            "text": "According to Reuters, Apple Inc. reported Q3 revenue of $81.8 billion, down 1.4% year-over-year, while iPhone sales rose 2.8% to $39.67 billion. CEO Tim Cook stated that the company continues to see strong demand in emerging markets.",
            "expected": 1  # REAL
        },
        {
            "text": "Marine biologists at the University of Panama discovered a new species of deep-sea coral off the coast of Panama, marking a significant breakthrough in marine biology research. Dr. Maria Rodriguez, lead researcher, confirmed the findings in the journal Nature.",
            "expected": 1  # REAL
        },
        # Fake news examples
        {
            "text": "Scientists Discover That Drinking Coffee Gives You Superhuman Powers! A groundbreaking study claims that drinking 10 cups of coffee daily will allow you to read minds and fly.",
            "expected": 0  # FAKE
        },
        {
            "text": "Breaking: Government Admits Earth is Actually Flat! Anonymous sources within NASA reveal decades-long conspiracy to hide the truth about our flat planet.",
            "expected": 0  # FAKE
        },
        {
            "text": "New Research Shows Chocolate Makes You Immortal! A study by Dr. MadeUp at the Institute of Wishful Thinking suggests eating chocolate daily grants eternal life.",
            "expected": 0  # FAKE
        }
    ]
    
    correct = 0
    total = len(test_texts)
    print("\nPrediction Results:")
    print("-" * 80)
    
    for test_case in test_texts:
        result = predict_with_improved_model(test_case['text'], classifier)
        prediction = result['prediction']
        confidence = result['confidence']
        expected = test_case['expected']
        
        is_correct = prediction == expected
        if is_correct:
            correct += 1
        
        print(f"\nText: {test_case['text'][:150]}...")
        print(f"Expected: {REVERSE_LABEL_MAP[expected]}")
        print(f"Predicted: {REVERSE_LABEL_MAP[prediction]}")
        print(f"Confidence: {confidence:.3f}")
        print(f"Correct: {'✓' if is_correct else '✗'}")
        print("-" * 80)
    
    accuracy = correct / total
    print(f"\nOverall Accuracy: {accuracy:.2%}")
    print(f"Correct Predictions: {correct}/{total}")
    
    # Now test with some edge cases
    print("\nTesting edge cases...")
    edge_cases = [
        # Complex cases with mixed signals
        {
            "text": "While experts at Harvard suggest climate change impacts are severe, some industry reports claim economic benefits. According to EPA data, temperatures rose 2°C, but the long-term implications remain debated.",
            "expected": 1  # REAL
        },
        {
            "text": "Sources claim a major tech company is developing revolutionary AI, but no official confirmation. Anonymous insiders suggest breakthrough capabilities, while skeptics question the validity.",
            "expected": 0  # FAKE
        }
    ]
    
    print("\nEdge Case Results:")
    print("-" * 80)
    for case in edge_cases:
        result = predict_with_improved_model(case['text'], classifier)
        prediction = result['prediction']
        print(f"\nText: {case['text'][:150]}...")
        print(f"Expected: {REVERSE_LABEL_MAP[case['expected']]}")
        print(f"Predicted: {REVERSE_LABEL_MAP[prediction]}")
        print(f"Confidence: {result['confidence']:.3f}")
        print("-" * 80)
    
    # Analysis of confidence distribution
    print("\nConfidence Analysis:")
    confidences = []
    is_correct = []
    
    for test_case in test_texts + edge_cases:
        result = predict_with_improved_model(test_case['text'], classifier)
        confidences.append(result['confidence'])
        is_correct.append(result['prediction'] == test_case['expected'])
    
    confidences = np.array(confidences)
    is_correct = np.array(is_correct)
    
    print(f"Average confidence for correct predictions: {confidences[is_correct].mean():.3f}")
    if len(confidences[~is_correct]) > 0:
        print(f"Average confidence for incorrect predictions: {confidences[~is_correct].mean():.3f}")
    
    # Plot confidence distribution
    plt.figure(figsize=(10, 6))
    plt.hist([confidences[is_correct], confidences[~is_correct]], 
             label=['Correct', 'Incorrect'], 
             bins=10, alpha=0.7)
    plt.title('Confidence Distribution')
    plt.xlabel('Confidence Score')
    plt.ylabel('Count')
    plt.legend()
    plt.savefig('confidence_distribution.png')
    plt.close()

if __name__ == "__main__":
    evaluate_model()