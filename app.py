from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
from extract_mfcc import extract_mfcc 
import sys
import os

# Handle Windows encoding issues for console output
try:
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')
except (AttributeError, IOError):
    pass

app = Flask(__name__)

# Load the trained model
try:
    model = load_model('deepfake_audio_model.h5')
except Exception as e:
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/accuracy')
def accuracy():
    return render_template('accuracy.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('result.html', result="Error: No file part", color="danger")
    
    file = request.files['file']
    if file.filename == '':
        return render_template('result.html', result="Error: No selected file", color="danger")

    if not file.filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac')):
        return render_template('result.html', result="Error: Unsupported file format. Please upload .wav, .mp3, .m4a, or .flac", color="danger")

    try:
        # Secure file saving
        import os
        temp_path = 'temp_prediction_audio.wav'
        file.save(temp_path)

        # Extract features
        features = extract_mfcc(temp_path)
        features = np.expand_dims(features, axis=0) # Shape: (1, 13, 1)

        # Predict
        prediction = model.predict(features)
        
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

        # Handle result
        # Assuming prediction[0][0] is the probability of "Fake"
        is_fake = prediction[0][0] > 0.5
        result = "Fake" if is_fake else "Real"
        confidence = prediction[0][0] if is_fake else (1 - prediction[0][0])
        confidence_pct = round(float(confidence) * 100, 2)
        
        color = "danger" if is_fake else "success"

        return render_template('result.html', 
                             result=result, 
                             color=color, 
                             confidence=f"{confidence_pct}%",
                             is_fake=is_fake)

    except Exception as e:
        import traceback
        try:
            print(traceback.format_exc())
        except UnicodeEncodeError:
            print(f"Error occurred, but traceback could not be printed due to encoding issues: {str(e).encode('ascii', 'ignore').decode('ascii')}")
        
        return render_template('result.html', result=f"Error processing audio: {str(e)}", color="danger")

if __name__ == '__main__':
    app.run(debug=True)
