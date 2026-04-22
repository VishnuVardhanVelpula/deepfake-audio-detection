from tensorflow.keras.models import load_model
import os

model_path = 'deepfake_audio_model.h5'
if os.path.exists(model_path):
    try:
        model = load_model(model_path)
        print("Model loaded successfully!")
        model.summary()
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Model file {model_path} not found.")
