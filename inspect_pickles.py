#!/usr/bin/env python3
import pickle, os

paths = [
    'pickle/pipeline.pkl',
    'jupyter_project/pipeline.pkl'
]

def inspect(path):
    print('\n==', path, '==')
    if not os.path.exists(path):
        print('MISSING')
        return
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    print('Type:', type(obj))
    # Try to detect sklearn Pipeline
    try:
        steps = getattr(obj, 'steps', None)
        if steps:
            print('Pipeline steps:')
            for name, comp in steps:
                print(' -', name, type(comp))
                # heuristics for fitted indicators
                fitted = []
                for attr in ('idf_', 'vocabulary_', 'classes_', 'coef_'):
                    if hasattr(comp, attr):
                        fitted.append(attr)
                if fitted:
                    print('   fitted indicators:', fitted)
                else:
                    print('   no fitted indicators found')
        else:
            # print basic attrs
            for attr in ('vocabulary_', 'idf_', 'classes_', 'coef_'):
                if hasattr(obj, attr):
                    print('Has', attr)
    except Exception as e:
        print('Error inspecting:', e)

for p in paths:
    inspect(p)
