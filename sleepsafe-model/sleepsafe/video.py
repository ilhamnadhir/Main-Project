"""Frame loop, probability smoothing, alert state machine and timeline evaluation.
Pure numpy/OpenCV - the SAME code runs on a laptop, a Pi, or a cloud server."""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .imgops import crop_resize, roi_crop
from .metrics import softmax
from .schema import AIRWAY_CLASSES, POSTURE_CLASSES, PRONE_ID


def iter_frames(path, target_fps=2.0, max_seconds=None):
    """Yield (t_seconds, frame_RGB_uint8) sampled at ~target_fps. Never raises on a bad frame - yields (t, None)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not np.isfinite(src) or src <= 0:
        src = 25.0
    step = max(1, int(round(src / target_fps)))
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / src
            if max_seconds is not None and t > max_seconds:
                break
            if i % step == 0:
                ok, fr = cap.retrieve()
                yield t, (fr[:, :, ::-1].copy() if ok and fr is not None else None)
            i += 1
    finally:
        cap.release()


# ----------------------------------------------------------------------------- predictors
class OnnxPredictor:
    """Runs the exported ONNX model. Input preprocessing is IDENTICAL to training (imgops.crop_resize)."""

    def __init__(self, onnx_path, size, T_posture=1.0, T_airway=1.0, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size, self.Tp, self.Ta = size, T_posture, T_airway

    def predict_patch(self, patch_rgb):
        x = patch_rgb.transpose(2, 0, 1)[None].astype(np.float32)  # 0..255, normalisation is inside the graph
        lp, la = self.sess.run(None, {self.inp: x})
        return softmax(lp, self.Tp)[0], softmax(la, self.Ta)[0]

    def predict(self, frame_rgb, roi=None, expand_box=None):
        if roi is not None:
            patch = roi_crop(frame_rgb, roi, self.size)
        elif expand_box is not None:
            x, y, w, h = expand_box
            patch = crop_resize(frame_rgb, x + w / 2, y + h / 2, max(w, h) * 1.3, self.size)[0]
        else:
            H, W = frame_rgb.shape[:2]
            patch = roi_crop(frame_rgb, (0, 0, W, H), self.size)
        return self.predict_patch(patch)


# ----------------------------------------------------------------------------- alert logic
@dataclass
class AlertConfig:
    tau_s: float = 3.0            # EMA time-constant (seconds) - independent of FPS
    prone_on: float = 0.30        # TUNE on validation video: P(prone) needed to start counting
    prone_off: float = 0.15
    airway_on: float = 0.50       # P(partial)+P(blocked)
    airway_off: float = 0.30
    hold_on_s: float = 4.0        # condition must persist this long before alarm
    hold_off_s: float = 6.0       # must stay clear this long before alarm is cancelled
    conf_min: float = 0.55        # below this max-probability the frame is 'uncertain'
    stale_s: float = 15.0         # no valid frame for this long => SENSOR FAULT alarm (dead-man's switch)


@dataclass
class AlertState:
    cfg: AlertConfig = field(default_factory=AlertConfig)
    t_last: float = None
    t_last_valid: float = None
    ema_posture: np.ndarray = None
    ema_airway: np.ndarray = None
    _since: dict = field(default_factory=dict)
    active: dict = field(default_factory=lambda: {"prone": False, "airway": False, "fault": False})
    events: list = field(default_factory=list)   # (kind, t_start, t_end or None)
    uncertain_frames: int = 0
    valid_frames: int = 0

    def _ema(self, old, new, dt):
        if old is None:
            return new.copy()
        a = 1.0 - np.exp(-max(dt, 1e-3) / self.cfg.tau_s)
        return (1 - a) * old + a * new

    def _gate(self, kind, cond_on, cond_off, t):
        """hysteresis + hold timers. returns True if state changed."""
        c = self.cfg
        if not self.active[kind]:
            if cond_on:
                self._since.setdefault(kind + "_on", t)
                if t - self._since[kind + "_on"] >= c.hold_on_s:
                    self.active[kind] = True
                    self.events.append([kind, self._since[kind + "_on"], None])
                    self._since.pop(kind + "_on", None)
                    return True
            else:
                self._since.pop(kind + "_on", None)
        else:
            if cond_off:
                self._since.setdefault(kind + "_off", t)
                if t - self._since[kind + "_off"] >= c.hold_off_s:
                    self.active[kind] = False
                    for e in reversed(self.events):
                        if e[0] == kind and e[2] is None:
                            e[2] = t
                            break
                    self._since.pop(kind + "_off", None)
                    return True
            else:
                self._since.pop(kind + "_off", None)
        return False

    def update(self, t, p_posture=None, p_airway=None):
        """Call once per sampled frame. p_* = calibrated probability vectors, or None when the frame/baby is invalid."""
        c = self.cfg
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last = t
        valid = p_posture is not None
        if valid:
            self.valid_frames += 1
            self.t_last_valid = t
            if float(np.max(p_posture)) < c.conf_min:
                self.uncertain_frames += 1
            self.ema_posture = self._ema(self.ema_posture, np.asarray(p_posture, float), dt)
            if p_airway is not None:
                self.ema_airway = self._ema(self.ema_airway, np.asarray(p_airway, float), dt)
            pr = float(self.ema_posture[PRONE_ID])
            self._gate("prone", pr >= c.prone_on, pr <= c.prone_off, t)
            if self.ema_airway is not None:
                bad = float(1.0 - self.ema_airway[0])  # 1 - P(clear)
                self._gate("airway", bad >= c.airway_on, bad <= c.airway_off, t)
        # dead-man's switch: if no valid frame for stale_s, raise FAULT immediately (no hold timer)
        if (self.t_last_valid is not None and not self.active["fault"]
                and (t - self.t_last_valid) >= c.stale_s):
            self.active["fault"] = True
            self.events.append(["fault", t, None])
        if self.active["fault"] and valid:
            self.active["fault"] = False
            for e in reversed(self.events):
                if e[0] == "fault" and e[2] is None:
                    e[2] = t
                    break
        return dict(t=t, valid=valid, alarms=dict(self.active),
                    p_prone=None if self.ema_posture is None else float(self.ema_posture[PRONE_ID]),
                    p_airway_bad=None if self.ema_airway is None else float(1 - self.ema_airway[0]),
                    posture=None if self.ema_posture is None else POSTURE_CLASSES[int(self.ema_posture.argmax())],
                    airway=None if self.ema_airway is None else AIRWAY_CLASSES[int(self.ema_airway.argmax())])

    def close(self, t_end):
        for e in self.events:
            if e[2] is None:
                e[2] = t_end
        return self.events


# ----------------------------------------------------------------------------- timeline evaluation
def evaluate_timeline(pred_events, gt_events, kinds=("prone", "airway"), grace_s=10.0, duration_s=None):
    """pred_events: [(kind, start, end)], gt_events: [(kind, start, end)] (hazard episodes you labelled).
    Per kind: episode recall (alarm starts within [gt_start, gt_end+grace]), median delay, false alarms (+ per hour)."""
    out = {}
    for k in kinds:
        P = [(s, e) for kk, s, e in pred_events if kk == k]
        G = [(s, e) for kk, s, e in gt_events if kk == k]
        hit, delays = 0, []
        for gs, ge in G:
            starts = [s for s, _ in P if gs - 1e-9 <= s <= ge + grace_s]
            if starts:
                hit += 1
                delays.append(min(starts) - gs)
        fa = 0
        for ps, pe in P:
            if not any(ps <= ge + grace_s and pe >= gs - grace_s for gs, ge in G):
                fa += 1
        out[k] = dict(episodes=len(G), detected=hit, recall=hit / len(G) if G else float("nan"),
                      median_delay_s=float(np.median(delays)) if delays else float("nan"),
                      worst_delay_s=float(np.max(delays)) if delays else float("nan"),
                      false_alarms=fa, false_alarms_per_hour=fa / (duration_s / 3600) if duration_s else float("nan"))
    return out


def run_video(path, predictor, state, roi=None, target_fps=2.0, max_seconds=None, writer=None, font_scale=0.6):
    """Full pipeline over a video file. Returns (timeline list[dict], events)."""
    rows, t_end = [], 0.0
    t0 = time.time()
    for t, fr in iter_frames(path, target_fps, max_seconds):
        t_end = t
        if fr is None:
            r = state.update(t, None, None)
        else:
            pp, pa = predictor.predict(fr, roi=roi)
            r = state.update(t, pp, pa)
        rows.append(r)
        if writer is not None and fr is not None:
            img = fr[:, :, ::-1].copy()
            col = (0, 0, 255) if any(r["alarms"].values()) else (0, 160, 0)
            txt = f"t={t:6.1f}s {r['posture']} / {r['airway']}  prone={r['p_prone']:.2f} airway_bad={r['p_airway_bad']:.2f}"
            cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, 2, cv2.LINE_AA)
            if any(r["alarms"].values()):
                cv2.putText(img, "ALARM: " + ",".join(k for k, v in r["alarms"].items() if v), (8, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale + 0.1, (0, 0, 255), 2, cv2.LINE_AA)
            if roi is not None:
                cv2.rectangle(img, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (255, 200, 0), 2)
            writer.write(img)
    state.close(t_end)
    return rows, state.events, dict(seconds_video=t_end, seconds_compute=time.time() - t0, frames=len(rows))
