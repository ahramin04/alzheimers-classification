from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
from numpy.random import _pickle as random_pickle

# Patch numpy bit generator unpickling to handle class references in pickled RNG state
_orig_bitgen_ctor = random_pickle.__bit_generator_ctor


def _patched_bitgen_ctor(bit_generator_name, *args, **kwargs):
    if isinstance(bit_generator_name, type):
        try:
            return bit_generator_name(*args, **kwargs)
        except Exception:
            pass
    return _orig_bitgen_ctor(bit_generator_name, *args, **kwargs)


random_pickle.__bit_generator_ctor = _patched_bitgen_ctor

app = Flask(__name__)

# Load model and feature names
MODEL_PATH = 'alzheimers_model.pkl'
FEATURE_NAMES_PATH = 'feature_names.pkl'

# Check if model file exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. "
        "Please ensure the model file is in the same directory as app.py"
    )

# Load the model (which includes the preprocessing pipeline)
model = joblib.load(MODEL_PATH)

# Load feature names
if os.path.exists(FEATURE_NAMES_PATH):
    feature_names = joblib.load(FEATURE_NAMES_PATH)
else:
    # If feature names file doesn't exist, we'll infer from the model
    # This is a fallback - ideally feature_names.pkl should exist
    feature_names = None

@app.route('/')
def home():
    """Render the home page with the prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for making predictions"""
    try:
        # Get data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Ensure all required features are present
        # The model pipeline will handle preprocessing
        prediction = model.predict(df)
        prediction_proba = model.predict_proba(df)
        
        # Get probability of Alzheimer's (class 1)
        alzheimers_probability = float(prediction_proba[0][1])
        no_alzheimers_probability = float(prediction_proba[0][0])
        
        result = {
            'prediction': int(prediction[0]),
            'prediction_label': 'Alzheimer\'s Detected' if prediction[0] == 1 else 'No Alzheimer\'s',
            'probability': {
                'alzheimers': round(alzheimers_probability * 100, 2),
                'no_alzheimers': round(no_alzheimers_probability * 100, 2)
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_form', methods=['POST'])
def predict_form():
    """Handle form submission from the web interface"""
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Convert form data to appropriate types
        data = {}
        for key, value in form_data.items():
            # Try to convert to float, if fails keep as string
            try:
                if '.' in value:
                    data[key] = float(value)
                else:
                    data[key] = int(value)
            except ValueError:
                data[key] = value
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Make prediction
        prediction = model.predict(df)
        prediction_proba = model.predict_proba(df)
        
        # Get probability of Alzheimer's (class 1)
        alzheimers_probability = float(prediction_proba[0][1])
        no_alzheimers_probability = float(prediction_proba[0][0])
        
        result = {
            'prediction': int(prediction[0]),
            'prediction_label': 'Alzheimer\'s Detected' if prediction[0] == 1 else 'No Alzheimer\'s',
            'probability': {
                'alzheimers': round(alzheimers_probability * 100, 2),
                'no_alzheimers': round(no_alzheimers_probability * 100, 2)
            }
        }
        
        return render_template('result.html', result=result)
    
    except Exception as e:
        return render_template('error.html', error=str(e))

if __name__ == '__main__':
    # For local development
    app.run(debug=True, host='0.0.0.0', port=5000)

