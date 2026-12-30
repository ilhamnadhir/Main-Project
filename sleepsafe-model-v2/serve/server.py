"""CLOUD / LAPTOP server for the head-up model (bundle made by notebooks 05 + 08). Run from the sleepsafe-model-v2 folder:
    pip install -r requirements.txt
    python serve/server.py --bundle model --head right --port 8000
--head = where the baby's HEAD points in the camera picture: up, right, down or left. The server turns the picture head-up.
         It must match how the camera is mounted. If the baby turns round in the cot, this setting becomes wrong.
Send a tight picture of the baby (serve/client_roi.py --roi ...). Position alarm = the rule saved in notebook 08.
FAILURE MODES: this file notices missing pictures only when /status is asked; the device client has its own
local alarm for 'server not reachable'. University prototype: it must not replace an adult checking on the baby."""
import argparse
import hmac
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sleepsafe import alarm  # noqa: E402


def create_app(bundle, head="up", api_token=None, view="whole baby"):
    from flask import Flask, jsonify, request
    app = Flask(__name__)
    pred, new_alarm, meta = alarm.load(bundle, head, view)
    states, lock = {}, threading.Lock()
    name = lambda k: meta["position_alarm"] if k == "prone" else k

    def allowed():
        return api_token is None or hmac.compare_digest(request.headers.get("Authorization", "").encode(), f"Bearer {api_token}".encode())

    def answer(st):
        return {name(k): bool(v) for k, v in st.active.items()}

    @app.get("/health")
    def health():
        return jsonify(ok=True, devices=len(states), model=meta.get("source_run"), head=head, position_alarm=meta["position_alarm"])

    @app.post("/frame")
    def frame():
        if not allowed():
            return jsonify(error="unauthorised"), 401
        img = cv2.imdecode(np.frombuffer(request.get_data() or b"\0", np.uint8), cv2.IMREAD_COLOR)
        with lock:
            st = states.setdefault(request.headers.get("X-Device", "default"), new_alarm())
            r = st.update(time.time(), *(pred.predict(img[:, :, ::-1]) if img is not None else (None, None)))
            return jsonify(valid=r["valid"], alarms=answer(st), posture=r["posture"], face=r["airway"],
                           position_score=r["position_score"], face_score=r["p_airway_bad"])

    @app.get("/status")
    def status():
        if not allowed():
            return jsonify(error="unauthorised"), 401
        now, out = time.time(), {}
        with lock:
            for dev, st in states.items():
                if st.t_last_valid is not None and now - st.t_last_valid >= st.cfg.stale_s:
                    st.update(now, None, None)
                out[dev] = dict(alarms=answer(st), seconds_since_picture=None if st.t_last_valid is None else round(now - st.t_last_valid, 1),
                                events=[[name(k), s, e] for k, s, e in st.events[-20:]])
        return jsonify(out)

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--head", choices=list(alarm.TURNS), required=True, help="where the baby's head points in the camera picture")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--token", default=None, help="shared secret; devices send 'Authorization: Bearer <token>'")
    ap.add_argument("--closeup", action="store_true", help="the camera sees only the face, not the whole baby")
    a = ap.parse_args()
    create_app(a.bundle, a.head, a.token, alarm.VIEWS[int(a.closeup)]).run(host="0.0.0.0", port=a.port)   # demo server: use waitress/gunicorn for anything more
