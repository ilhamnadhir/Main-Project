# Robust Baby Cry Detection System

A machine learning-based baby cry detection system designed to distinguish infant crying from typical environmental and background sounds, including human speech, patient monitor beeps, and fan noise.

The system uses acoustic feature extraction and a Support Vector Machine (SVM) classifier to identify baby crying from audio input. It is designed for integration into a cloud-based infant monitoring application.

## 🧠 Model & Architecture

- **Classifier:** Support Vector Machine (SVM) with an RBF kernel.
- **Feature Extraction:** MFCC-based acoustic feature analysis.
- **Input Dimension:** 246-dimensional feature vectors.
- **Classification:** Baby Cry / Not Baby Cry.
- **Decision Threshold:** 0.45 (configured for improved cry detection sensitivity).

### Feature Extraction Pipeline

- **MFCCs (Mel-Frequency Cepstral Coefficients):** Captures important spectral characteristics of audio signals.
- **Dynamic Deltas:** First- and second-order derivatives capture temporal changes in audio.
- **Spectral Descriptors:** Spectral Centroid, Spectral Flatness, and Zero Crossing Rate help distinguish baby cries from environmental sounds and continuous background noise.

## 📁 Project Structure

```text
Baby_Monitoring_GitHub/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    └── baby_cry_detector.pkl
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Baby_Monitoring_GitHub
```

### 2. Install Dependencies

Ensure Python is installed.

```bash
pip install -r requirements.txt
```

## 🚀 Running the Application

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### API Documentation

Once the application is running, access the interactive API documentation:

```text
http://localhost:8000/docs
```

The API can receive audio input, process it using the trained model, and return a baby cry classification result.

## 🔬 Technologies Used

- Python
- Scikit-learn
- Support Vector Machine (SVM)
- Librosa
- NumPy
- FastAPI
- Uvicorn

## 🎯 Project Objective

To develop an audio-based infant monitoring component that can identify baby crying while distinguishing it from common environmental and background sounds.

The system is intended to serve as one component of a broader privacy-focused infant monitoring solution.

---

**Note:** This system is an experimental monitoring aid and should not replace direct caregiver supervision or certified medical monitoring equipment.
