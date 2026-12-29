"""Reference CLOUD inference server (Flask + ONNX Runtime). Run on any small VM / Render / Railway / your laptop:
    pip install flask onnxruntime opencv-python-headless numpy
    python serve/server.py --bundle exports/deploy_bundle --port 8000
The device (Pi / ESP32-CAM / phone) POSTs a JPEG every 0.5-2 s:   curl -X POST --data-binary @frame.jpg \
    -H 'X-Device: crib1' http://SERVER:8000/frame
FAILURE MODES YOU MUST DESIGN FOR (a monitor that silently stops is worse than none):
  * device/Wi-Fi dies  -> the server notices 'no frame for stale_s' and raises a FAULT alarm (done here)
  * server dies        -> only something OUTSIDE the server can notice: have the device expect an ACK and sound a local
                          buzzer / use a free uptime monitor that pings /health and pages you. (Not solved by this file.)
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sleepsafe.video import AlertConfig, AlertState, OnnxPredictor  # noqa: E402


def create_app(predictor, cfg: AlertConfig, api_token=None):
    from flask import Flask, jsonify, request
    app = Flask(__name__)
    states, lock = {}, threading.Lock()

    def check_auth():
        return api_token is None or request.headers.get("Authorization", "") == f"Bearer {api_token}"

    @app.get("/health")
    def health():
        return jsonify(ok=True, devices=len(states))

    @app.post("/frame")
    def frame():
        if not check_auth():
            return jsonify(error="unauthorised"), 401
        dev = request.headers.get("X-Device", "default")
        arr = np.frombuffer(request.get_data(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        t = time.time()
        with lock:
            st = states.setdefault(dev, AlertState(cfg))
            if img is None:
                r = st.update(t, None, None)
            else:
                pp, pa = predictor.predict(img[:, :, ::-1])
                r = st.update(t, pp, pa)
        return jsonify({k: v for k, v in r.items() if k != "t"})

    @app.get("/status")
    def status():
        if not check_auth():
            return jsonify(error="unauthorised"), 401
        now, out = time.time(), {}
        with lock:
            for dev, st in states.items():
                st.update(now, None, None) if (st.t_last_valid is not None and now - st.t_last_valid >= cfg.stale_s) else None
                out[dev] = dict(alarms=dict(st.active), seconds_since_frame=None if st.t_last_valid is None else round(now - st.t_last_valid, 1),
                                events=st.events[-20:])
        return jsonify(out)

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--token", default=None, help="shared secret; devices send 'Authorization: Bearer <token>'")
    a = ap.parse_args()
    b = Path(a.bundle)
    meta = json.loads((b / "bundle.json").read_text())
    pred = OnnxPredictor(b / meta["onnx"], meta["input_size"], meta["temperature"]["posture"], meta["temperature"]["airway"])
    cfg = AlertConfig(**meta["alert_config"])
    create_app(pred, cfg, a.token).run(host="0.0.0.0", port=a.port)   # use gunicorn/waitress for anything beyond a demo
