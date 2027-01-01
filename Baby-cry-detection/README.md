# Robust Baby Cry Detection System

A production-grade machine learning application utilizing acoustic analysis to classify baby crying versus typical environmental or hospital background noises (e.g., patient monitor beeps, talking, and fans).

## 🧠 Model & Architecture Details

- **Classifier**: Support Vector Machine (SVM) with an RBF kernel.
- **Input Dimension**: 246-dimensional numerical feature vectors.
- **Feature Extraction Pipeline**:
  - **MFCCs (Mel-Frequency Cepstral Coefficients)**: 40 coefficients capturing spectral envelopes.
  - **Dynamic Deltas**: First (delta) and second (double-delta) order temporal derivatives to model rapid frequency transitions.
  - **Spectral Boundary Descriptors**: Spectral Centroid, Spectral Flatness, and Zero Crossing Rate (ZCR) integrated specifically to distinguish baby screams from high-frequency pure tones (such as hospital monitor alarms) and continuous low-frequency hums (such as hospital fan noise).
- **Decision Tuning**: Leverages a calibrated class probability decision threshold of `0.45` to optimize sensitivity while minimizing false-positive alerts.

## 📁 Project Structure

```text
├── app.py                     # FastAPI cloud microservice deployment application
├── predict.py                 # Standalone script to perform inference on audio files
├── mic_detector.py            # Real-time microphone monitor audio streaming script
├── requirements.txt           # Python dependency requirements configuration file
├── models/
│   └── baby_cry_detector.pkl  # Trained spectrally-enhanced robust SVM model binary
└── README.md                  # System instruction and information manual
```

## ⚙️ Installation & Local Setup

Ensure you have Python (version 3.8 to 3.13) installed. Next, install the necessary libraries:

```bash
pip install -r requirements.txt
```

*Note: On Linux or macOS, if you encounter issues installing `sounddevice` or accessing audio drivers, ensure `portaudio` is installed on your system:*
- **macOS**: `brew install portaudio`
- **Ubuntu/Debian**: `sudo apt-get install portaudio19-dev python3-pyaudio`

## 🚀 Execution Guide

### 1. Run the REST API Cloud Service (FastAPI)
Start the microservice using the Uvicorn ASGI server:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
You can access your interactive OpenAPI documentation dashboard at: `http://localhost:8000/docs`.

### 2. Run Standalone Inference on an Audio File
To test prediction on a single audio clip (such as a `.wav` or `.mp3` file):
```bash
python predict.py path/to/your/audio.wav
```

### 3. Run Real-Time Microphone Stream Monitor
To turn your computer into an active monitor that listens through your local microphone in continuous 2-second windows:
```bash
python mic_detector.py
```
