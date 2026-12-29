"""Example DEVICE side (Raspberry Pi / PC with a camera). Sends a JPEG every `period` seconds to the cloud server and
sounds a LOCAL alarm if (a) the server says alarm, or (b) the server does not answer (fail-safe).
    pip install opencv-python-headless requests
    python serve/client_example.py --url http://SERVER:8000 --device crib1 --token SECRET --camera 0
Replace `local_alarm()` with a GPIO buzzer / LED call on the Pi (e.g. gpiozero.Buzzer)."""
import argparse
import time

import cv2
import requests


def local_alarm(reason):
    print("\a!!! LOCAL ALARM:", reason, flush=True)


def run(url, device, token, camera=0, period=1.0, timeout=3.0, max_fail=5, max_frames=None, source=None):
    cap = cv2.VideoCapture(source if source is not None else camera)
    fails, sent = 0, 0
    headers = {"X-Device": device, **({"Authorization": f"Bearer {token}"} if token else {})}
    while max_frames is None or sent < max_frames:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            local_alarm("camera read failed")
        else:
            ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            try:
                r = requests.post(f"{url}/frame", data=enc.tobytes(), headers=headers, timeout=timeout)
                r.raise_for_status()
                fails = 0
                al = [k for k, v in r.json()["alarms"].items() if v]
                if al:
                    local_alarm("server reports " + ",".join(al))
            except Exception as e:
                fails += 1
                if fails >= max_fail:
                    local_alarm(f"cannot reach server ({fails} consecutive failures: {type(e).__name__})")
        sent += 1
        time.sleep(max(0.0, period - (time.time() - t0)))
    cap.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--device", default="crib1")
    ap.add_argument("--token", default=None); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--period", type=float, default=1.0)
    a = ap.parse_args()
    run(a.url, a.device, a.token, a.camera, a.period)
