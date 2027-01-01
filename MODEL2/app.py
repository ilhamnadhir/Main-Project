```python
import os
import tempfile
import joblib
import librosa
import numpy as np

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException

# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Baby Cry Detection API",
    description="Robust Baby Cry Detection using an SVM classifier and 246 acoustic features.",
    version="1.1"
)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "baby_cry_detector.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model_data = joblib.load(MODEL_PATH)

if isinstance(model_data, dict):
    model = model_data["model"]
    threshold = float(model_data["threshold"])
else:
    model = model_data
    threshold = 0.45

# Verify expected feature dimension
EXPECTED_FEATURES = 246

if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != EXPECTED_FEATURES:
        raise ValueError(
            f"Model expects {model.n_features_in_} features, "
            f"but API extracts {EXPECTED_FEATURES}."
        )

# Identify the actual CRY class
classes = list(model.classes_)

if 1 in classes:
    CRY_CLASS = 1
elif "cry" in [str(c).lower() for c in classes]:
    CRY_CLASS = classes[
        [str(c).lower() for c in classes].index("cry")
    ]
else:
    raise ValueError(
        f"Could not identify the CRY class. Model classes: {classes}"
    )

CRY_INDEX = classes.index(CRY_CLASS)

print("Baby Cry Detection Model Loaded Successfully")
print("Model classes:", classes)
print("Expected features:", EXPECTED_FEATURES)
print("Cry threshold:", threshold)


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Uploaded audio file is empty.")

    # MFCC features: 40 coefficients
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    # Delta features
    delta = librosa.feature.delta(mfcc)

    # Delta-delta features
    delta2 = librosa.feature.delta(
        mfcc,
        order=2
    )

    # Spectral features
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    )

    flatness = librosa.feature.spectral_flatness(
        y=audio
    )

    zcr = librosa.feature.zero_crossing_rate(
        y=audio
    )

    # Statistical spectral features
    spectral_features = np.concatenate([
        np.mean(centroid, axis=1),
        np.std(centroid, axis=1),

        np.mean(flatness, axis=1),
        np.std(flatness, axis=1),

        np.mean(zcr, axis=1),
        np.std(zcr, axis=1)
    ])

    # Final 246-feature vector
    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),

        np.mean(delta, axis=1),
        np.std(delta, axis=1),

        np.mean(delta2, axis=1),
        np.std(delta2, axis=1),

        spectral_features
    ])

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Feature extraction produced {len(features)} features "
            f"instead of {EXPECTED_FEATURES}."
        )

    return features.reshape(1, -1)


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "status": "running",
        "message": "Baby Cry Detection API is running!",
        "model": "Robust Expanded SVM",
        "features": EXPECTED_FEATURES,
        "threshold": threshold,
        "prediction_endpoint": "/predict",
        "documentation": "/docs"
    }


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = None

    try:

        # Validate uploaded file
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="No filename provided."
            )

        allowed_extensions = (
            ".wav",
            ".mp3",
            ".ogg",
            ".flac",
            ".m4a"
        )

        suffix = Path(file.filename).suffix.lower()

        if suffix not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Unsupported audio format."
            )

        # Read uploaded audio
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty."
            )

        if len(contents) > 20 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio file exceeds the 20 MB limit."
            )

        # Save temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(contents)
            temp_path = temp.name

        # Extract features
        features = extract_features(temp_path)

        # Predict probability
        probabilities = model.predict_proba(features)[0]

        cry_probability = float(
            probabilities[CRY_INDEX]
        )

        # Classification
        prediction = (
            "BABY CRY"
            if cry_probability >= threshold
            else "NOT CRY"
        )

        return {
            "success": True,
            "filename": file.filename,
            "prediction": prediction,
            "cry_probability": round(
                cry_probability * 100, 2
            ),
            "threshold": threshold,
            "model": "Robust Expanded SVM"
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
```
