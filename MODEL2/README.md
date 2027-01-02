# Baby Cry Detection System

An ML-based baby cry detection system designed to distinguish infant crying from common environmental and background sounds, including human speech, patient monitor beeps, and fan noise.

The system uses acoustic feature extraction and a Support Vector Machine (SVM) classifier to identify baby crying from audio input. It is developed as an audio-based component for integration into a privacy-focused, cloud-based infant monitoring application.

## 🧠 Model & Architecture

- **Classifier:** Support Vector Machine (SVM) with RBF kernel.
- **Feature Extraction:** MFCC-based acoustic feature analysis.
- **Input Dimension:** 246-dimensional acoustic feature vector.
- **Classification:** BABY CRY / NOT CRY.
- **Decision Threshold:** 0.45.
- **Preprocessing:** StandardScaler.
- **Model Type:** Robust Expanded SVM.

### Feature Extraction Pipeline

The system extracts 246 acoustic features from audio recordings.

**1. MFCC Features (240)**
- 40 Mel-Frequency Cepstral Coefficients.
- Mean and standard deviation.
- First-order delta coefficients.
- Second-order delta coefficients.

**2. Spectral Features (6)**
- Spectral Centroid.
- Spectral Flatness.
- Zero Crossing Rate.
- Mean and standard deviation of each descriptor.

These features capture the spectral and temporal characteristics of audio signals, helping the classifier distinguish infant crying from other sounds.

## 📁 Project Structure

```text
MODEL2/
│
├── app.py
├── requirements.txt
├── README.md
└── baby_cry_detector.pkl
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ilhamnadhir/Main-Project.git
cd Main-Project/MODEL2
```

### 2. Install Dependencies

Ensure Python 3.12 is installed.

```bash
pip install -r requirements.txt
```

## 🚀 Running the Application Locally

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### API Documentation

Once the application is running, access the interactive Swagger API documentation:

```text
http://localhost:8000/docs
```

Upload an audio recording through the `/predict` endpoint to receive the classification result and cry probability.

## ☁️ Cloud Deployment

The MODEL2 application is deployed as a cloud-based FastAPI service using Render.

**Live API:**

https://baby-cry-model2.onrender.com

**Interactive API Documentation:**

https://baby-cry-model2.onrender.com/docs

The cloud API accepts audio files through the `/predict` endpoint and returns the prediction result in JSON format.

### Sample API Response

```json
{
  "success": true,
  "filename": "baby_cry.wav",
  "prediction": "BABY CRY",
  "cry_probability": 0.99,
  "threshold": 0.45,
  "model": "Robust Expanded SVM"
}
```

*Example response format; probability shown is illustrative.*

## 🔬 Technologies Used

- Python 3.12
- Scikit-learn
- Support Vector Machine (SVM)
- Librosa
- NumPy
- SoundFile
- FastAPI
- Uvicorn
- Render Cloud Platform

## 🧪 Initial Testing

The deployed API has undergone preliminary testing with different audio inputs.

| Audio Input | Expected Output | Observed Output |
|---|---|---|
| Baby crying | BABY CRY | BABY CRY |
| Fan noise | NOT CRY | NOT CRY |

Additional testing with speech, laughter, monitor beeps and other environmental sounds is required to further evaluate classification performance.

## 🎯 Project Objective

To develop an audio-based infant monitoring component capable of identifying baby crying while distinguishing it from common environmental and background sounds.

The system is intended to function as one component of a broader privacy-focused infant monitoring solution, providing an API that can be integrated with other monitoring modules.

## ⚠️ Disclaimer

This system is an experimental machine learning-based monitoring aid. It is not a medical diagnostic system and should not replace direct caregiver supervision or certified medical monitoring equipment.
