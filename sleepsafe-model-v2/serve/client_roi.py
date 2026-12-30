"""DEVICE side with a FIXED CROP (ROI). Same as client_example.py, plus:
  * --roi x0,y0,x1,y1   crop the camera picture to the cot/baby area BEFORE sending. The server runs the model on
                         whatever it receives, so this is how the fixed region is applied. It also sends less of the
                         room to the cloud. Make the box fairly tight around the baby (about 1.8x the baby at most)
                         and roughly square.
  * --video FILE         read frames from a video file instead of a camera (for testing)
    pip install opencv-python-headless requests
    python serve/client_roi.py --url http://SERVER:8000 --device crib1 --token SECRET --camera 0 --roi 300,120,900,620
    python serve/client_roi.py --url http://127.0.0.1:8000 --video cot_01.mp4 --roi 300,120,900,620 --period 0.5
Replace `local_alarm()` with a GPIO buzzer / LED call on the Pi (e.g. gpiozero.Buzzer)."""
import argparse
import time

import cv2
import requests


def local_alarm(reason):
    print("\a!!! LOCAL ALARM:", reason, flush=True)


def crop_roi(frame, roi):
    """roi = (x0, y0, x1, y1) in pixels of the camera picture. Clipped to the picture; None = no crop."""
    if roi is None:
        return frame
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = roi
    x0, x1 = max(0, min(int(x0), W)), max(0, min(int(x1), W))
    y0, y1 = max(0, min(int(y0), H)), max(0, min(int(y1), H))
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise ValueError(f"ROI {roi} is outside or too small for a {W}x{H} picture")
    return frame[y0:y1, x0:x1]


def run(url, device, token, camera=0, period=1.0, timeout=3.0, max_fail=5, max_frames=None, source=None, roi=None):
    from_file = source is not None
    cap = cv2.VideoCapture(source if from_file else camera)
    fails, sent = 0, 0
    # a video file is played in real time: skip the frames that pass during one period
    skip = max(0, int(round((cap.get(cv2.CAP_PROP_FPS) or 25) * period)) - 1) if from_file else 0
    headers = {"X-Device": device, **({"Authorization": f"Bearer {token}"} if token else {})}
    while max_frames is None or sent < max_frames:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            if from_file:                      # end of the test video
                break
            local_alarm("camera read failed")
        else:
            ok, enc = cv2.imencode(".jpg", crop_roi(frame, roi), [cv2.IMWRITE_JPEG_QUALITY, 80])
            try:
                r = requests.post(f"{url}/frame", data=enc.tobytes(), headers=headers, timeout=timeout)
                r.raise_for_status()
                fails = 0
                j = r.json()
                if from_file:
                    print(f"{sent * period:5.1f}s", j.get("posture"), "/ face", j.get("face", j.get("airway")), flush=True)
                al = [k for k, v in j["alarms"].items() if v]
                if al:
                    local_alarm("server reports " + ",".join(al))
            except Exception as e:
                fails += 1
                if fails >= max_fail:
                    local_alarm(f"cannot reach server ({fails} consecutive failures: {type(e).__name__})")
        sent += 1
        for _ in range(skip):
            cap.grab()
        time.sleep(max(0.0, period - (time.time() - t0)))
    cap.release()
    return sent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--device", default="crib1")
    ap.add_argument("--token", default=None); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="test with a video file instead of a camera")
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 in pixels, e.g. 300,120,900,620")
    ap.add_argument("--period", type=float, default=1.0)
    a = ap.parse_args()
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    if roi is not None and len(roi) != 4:
        ap.error("--roi needs four numbers: x0,y0,x1,y1")
    run(a.url, a.device, a.token, a.camera, a.period, source=a.video, roi=roi)
