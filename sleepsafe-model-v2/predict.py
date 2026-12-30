"""Check one picture or one video from the command line.
    python predict.py photo.jpg --head up
    python predict.py video.mp4 --head right --roi 330,20,680,420 --out result.mp4
--head  where the baby's HEAD points in the picture: up, right, down or left
--roi   x0,y0,x1,y1 in pixels: a fairly tight box around the baby (default: the whole picture)
--closeup   the picture shows only the face"""
import argparse
import json
from pathlib import Path

import cv2

from sleepsafe import alarm

BUNDLE = Path(__file__).resolve().parent / "model"
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def predict(image_bgr, head="up", roi=None, closeup=False, _cache={}):
    """image_bgr: picture as read by cv2 -> dict with the position, the face and which levels are passed."""
    key = (head, closeup)
    if key not in _cache:
        _cache[key] = alarm.load(BUNDLE, head, alarm.VIEWS[int(closeup)])
    model, _, meta = _cache[key]
    position, face = model.predict(image_bgr[:, :, ::-1], roi=roi)
    p = {n: round(float(v), 3) for n, v in zip(meta["posture_classes"], position)}
    f = {n: round(float(v), 3) for n, v in zip(meta["airway_classes"], face)}
    return {"position": max(p, key=p.get), "position_probabilities": p, "face": max(f, key=f.get), "face_probabilities": f,
            "not_on_back": bool(1 - position[alarm.SUPINE_ID] >= meta["not_on_back"]["on"]),
            "face_not_clear": bool(1 - face[alarm.CLEAR_ID] >= meta["alert_config"]["airway_on"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--head", choices=list(alarm.TURNS), default="up")
    ap.add_argument("--roi", default=None)
    ap.add_argument("--closeup", action="store_true")
    ap.add_argument("--out", default=None, help="video only: save a copy with the results written on it")
    a = ap.parse_args()
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    if Path(a.file).suffix.lower() in VIDEO:
        model, new_alarm, _ = alarm.load(BUNDLE, a.head, alarm.VIEWS[int(a.closeup)])
        table, events = alarm.run(a.file, model, new_alarm(), roi=roi, out=a.out)
        print("position (frames):", table.posture.value_counts().to_dict())
        print("face (frames):    ", table.airway.value_counts().to_dict())
        print("alarms (name, start s, end s):", events or "none")
    else:
        img = cv2.imread(a.file)
        if img is None:
            raise SystemExit("Cannot read " + a.file)
        print(json.dumps(predict(img, a.head, roi, a.closeup), indent=1))
