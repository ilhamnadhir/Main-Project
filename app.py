
import os
import tempfile
import joblib
import librosa
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(
    title="Baby Cry Detection API (Robust Expanded Version)",
    description="API for detecting baby crying from audio utilizing 246-feature spectral expansion.",
    version="1.1"
)

# Configure to use our Spectrally Enhanced model path
MODEL_PATH = "/content/cry_detection_model_expanded.pkl"

# Load trained robust model
model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
threshold = model_data["threshold"]

def extract_features(audio_path):
    # Spectrally enhanced 16kHz feature extractor matching robust SVM
    audio, sr = librosa.load(audio_path, sr=16000)

    # MFCC pipeline (240 features)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Boundary Spectral Features (6 features to catch pure tones/sinusoids)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    flatness = librosa.feature.spectral_flatness(y=audio)
    zcr = librosa.feature.zero_crossing_rate(y=audio)

    spectral_features = np.concatenate([
        np.mean(centroid, axis=1), np.std(centroid, axis=1),
        np.mean(flatness, axis=1), np.std(flatness, axis=1),
        np.mean(zcr, axis=1), np.std(zcr, axis=1)
    ])

    features = np.concatenate([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(delta, axis=1), np.std(delta, axis=1),
        np.mean(delta2, axis=1), np.std(delta2, axis=1),
        spectral_features
    ])
    return features.reshape(1, -1)

@app.get("/")
def home():
    return {
        "message": "Baby Cry Detection API is running with the Spectrally Enhanced Robust model!"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_path = None
    try:
        suffix = os.path.splitext(file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(await file.read())
            temp_path = temp.name

        features = extract_features(temp_path)
        probabilities = model.predict_proba(features)[0]
        cry_probability = float(probabilities[1])

        prediction = (
            "BABY CRY"
            if cry_probability >= threshold
            else "NOT CRY"
        )

        return {
            "prediction": prediction,
            "cry_probability": round(cry_probability * 100, 2),
            "threshold": threshold
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
