import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensemble_model import train_ensemble_model, predict_ensemble

def main():
    # Train new model
    print("Training ensemble model...")
    pipeline = train_ensemble_model('jupyter_project/fake_or_real_news_training_CLEANED.csv')
    
    # Test with some real news examples
    test_texts = [
        "U.S. Consumer Confidence Falls to 106.1 in September. The Conference Board reports that consumer confidence dropped as Americans grew more concerned about the state of the job market and higher interest rates.",
        "According to Reuters, Apple Inc. reported Q3 revenue of $81.8 billion, down 1.4% year-over-year, while iPhone sales rose 2.8% to $39.67 billion. CEO Tim Cook stated that the company continues to see strong demand in emerging markets.",
        "Marine biologists at the University of Panama discovered a new species of deep-sea coral off the coast of Panama, marking a significant breakthrough in marine biology research. Dr. Maria Rodriguez, lead researcher, confirmed the findings in the journal Nature."
    ]
    
    print("\nTesting with real news examples:")
    for text in test_texts:
        result = predict_ensemble(text, pipeline)
        print(f"\nText: {text[:150]}...")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nReliability Indicators:")
        for feature, value in result['reliability_indicators'].items():
            print(f"  {feature}: {value}")
        print("-" * 80)

if __name__ == "__main__":
    main()