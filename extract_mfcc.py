import librosa
import numpy as np

def extract_mfcc(audio_file):
    # Load audio file at 16kHz for consistency
    y, sr = librosa.load(audio_file, sr=16000)
    
    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Take the mean of each MFCC across time frames
    mfcc = np.mean(mfcc.T, axis=0)
    
    # Reshape to (13, 1) for the model
    mfcc = mfcc.reshape(13, 1)
    
    return mfcc
