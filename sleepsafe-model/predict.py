"""Usage: python predict.py photo.jpg      (the baby should fill most of the picture)"""
import json
import sys
from pathlib import Path

import cv2

from sleepsafe.video import OnnxPredictor

HERE = Path(__file__).parent / "model"
META = json.loads((HERE / "bundle.json").read_text())
MODEL = OnnxPredictor(HERE / META["onnx"], META["input_size"], META["temperature"]["posture"], META["temperature"]["airway"])


def predict(image_bgr, roi=None):
    """image_bgr: picture as read by cv2. roi: optional (x0, y0, x1, y1) of the cot, in pixels."""
    posture, _ = MODEL.predict(image_bgr[:, :, ::-1].copy(), roi=roi)
    p = {name: round(float(v), 3) for name, v in zip(META["posture_classes"], posture)}
    return {"posture": max(p, key=p.get), "probabilities": p, "prone_warning": p["prone"] >= META["alert_config"]["prone_on"]}


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit("Cannot read " + sys.argv[1])
    print(json.dumps(predict(img), indent=1))
