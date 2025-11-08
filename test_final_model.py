import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from final_model import train_final_model, predict_final

def main():
    # Train new model
    print("Training final model...")
    pipeline = train_final_model('jupyter_project/fake_or_real_news_training_CLEANED.csv')
    
    # Test with some real news examples
    test_texts = [
        "U.S. Consumer Confidence Falls to 106.1 in September. The Conference Board reports that consumer confidence dropped as Americans grew more concerned about the state of the job market and higher interest rates.",
        "Apple Inc. reported Q3 revenue of $81.8 billion, down 1.4% year-over-year, while iPhone sales rose 2.8% to $39.67 billion.",
        "Scientists discover new species of deep-sea coral off the coast of Panama, marking a significant breakthrough in marine biology research."
    ]
    
    print("\nTesting with real news examples:")
    for text in test_texts:
        result = predict_final(text, pipeline)
        print(f"\nText: {text[:100]}...")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Features: {result['features']}")
        print(f"Processed text: {result['processed_text'][:100]}...")
        print("-" * 80)

if __name__ == "__main__":
    main()