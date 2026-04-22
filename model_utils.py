import numpy as np
import librosa

# Function to extract MFCC features from an audio file
def extract_mfcc(file_path, n_mfcc=13):
    audio, sample_rate = librosa.load(file_path, sr=16000)  # Load audio at 16kHz
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    mfcc = np.mean(mfcc.T, axis=0)  # Take the mean of MFCCs across time
    return mfcc
