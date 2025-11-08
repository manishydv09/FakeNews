#!/usr/bin/env python3
"""Simple runner to use the existing PredictionModel locally without running the Flask app.

Usage examples:
  - Run predictions for first 3 rows of the test CSV:
      python3 run_prediction.py --n 3

  - Predict a single custom text:
      python3 run_prediction.py --text "Some news text to classify"

The script imports `predictionModel.PredictionModel` which will load `pickle/pipeline.pkl` on import.
"""
import argparse
import os
import pandas as pd

from predictionModel import PredictionModel


def predict_from_text(text: str):
    m = PredictionModel(text)
    return m.predict()


def predict_from_csv(path: str, n: int = 3):
    df = pd.read_csv(path)
    results = []
    for i, row in df.head(n).iterrows():
        # Build a single text from title + text if available
        title = str(row.title) if 'title' in row and not pd.isna(row.title) else ''
        txt = str(row.text) if 'text' in row and not pd.isna(row.text) else ''
        full = (title + ' ' + txt).strip()
        out = predict_from_text(full)
        out['index'] = int(i)
        results.append(out)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', type=str, help='Single text to predict')
    parser.add_argument('--n', type=int, default=3, help='Number of rows from data CSV to predict')
    parser.add_argument('--data', type=str, default='data/fake_or_real_news_test.csv', help='Path to test CSV file')
    args = parser.parse_args()

    if args.text:
        out = predict_from_text(args.text)
        print('Prediction result:')
        print(out)
        return

    data_path = args.data
    if not os.path.exists(data_path):
        raise SystemExit(f"Data file not found: {data_path}")

    results = predict_from_csv(data_path, args.n)
    for r in results:
        print(f"Index: {r.get('index')}, Prediction: {r.get('prediction')}")
        original = r.get('original', '')
        print('Original (truncated to 300 chars):')
        print(original[:300])
        print('-' * 60)


if __name__ == '__main__':
    main()
