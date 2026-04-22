# DeepAudio - Deepfake Audio Detection

This project uses a Deep Learning model (CNN + LSTM/GRU) to detect whether an audio file is "Real" or "Fake" based on MFCC features.

## Prerequisites
- **Python 3.10+**
- **Operating System**: Windows (optimizations included for Windows console encoding).

## Setup Instructions

### 1. Extract the Project
Ensure all files are in the same directory:
- `app.py` (Main Flask application)
- `extract_mfcc.py` (Feature extraction logic)
- `deepfake_audio_model.h5` (Trained model)
- `templates/` (HTML layouts)
- `static/` (CSS and analysis images)
- `requirements.txt` (List of dependencies)

### 2. Create a Virtual Environment (Recommended)
Open your terminal in the project folder and run:
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
Install all required libraries using the provided requirements file:
```powershell
pip install -r requirements.txt
```
> [!NOTE]
> The project specifically requires `numpy<2.0.0` for compatibility with the `librosa` library. This is handled automatically by the requirements file.

### 4. Run the Application
To ensure no encoding issues on Windows, use the following commands to start the server:

**For PowerShell:**
```powershell
$env:PYTHONIOENCODING="utf-8"
python app.py
```

**For Command Prompt (CMD):**
```cmd
set PYTHONIOENCODING=utf-8
python app.py
```

### 5. Access the Web UI
Once the server starts, open your browser and go to:
`http://127.0.0.1:5000`

---

## Technical Details
- **Frontend**: Modern Glassmorphism UI built with HTML/CSS.
- **Backend**: Flask.
- **AI Model**: TensorFlow/Keras model using Conv1D and GRU layers.
- **Features**: 13 MFCC coefficients extracted at 16kHz sampling rate.
