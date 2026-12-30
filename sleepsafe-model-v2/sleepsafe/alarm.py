"""Alarm levels for the head-up model, chosen on VALIDATION data only, and the 'baby is not on its back' alarm.
Adds to the library without changing any existing file.

Two position rules:
  not_on_back : score = P(prone) + P(side)   -> one alarm for tummy AND side
  prone       : score = P(prone)             -> tummy only
The bundle keeps both levels. Old code that only knows 'prone' still reads a correct prone level from alert_config."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import metrics as mt, report
from .schema import AIRWAY_CLASSES, CLEAR_ID, POSTURE_CLASSES, PRONE_ID
from .video import AlertConfig, AlertState, OnnxPredictor, iter_frames

SUPINE_ID = POSTURE_CLASSES.index("supine")
LEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)
TURNS = {"up": 0, "right": 1, "down": 2, "left": 3}
TITLE = {"not_on_back": "NOT ON BACK", "prone": "PRONE", "airway": "FACE NOT CLEAR", "fault": "NO PICTURE"}


def _score(V, rule, temp):
    """-> (score, unsafe?) for every labelled row."""
    if rule == "airway":
        y, lg, _ = report.task_view(V, "airway")
        return 1 - mt.softmax(lg, temp["airway"])[:, CLEAR_ID], y != CLEAR_ID
    y, lg, _ = report.task_view(V, "posture")
    p = mt.softmax(lg, temp["posture"])
    return (p[:, PRONE_ID], y == PRONE_ID) if rule == "prone" else (1 - p[:, SUPINE_ID], y != SUPINE_ID)


def sweep(V, temp, video_source="air400"):
    """One row per rule and level: unsafe frames caught and false alarms, for old photos and for monitor video."""
    rows = []
    for rule in ("not_on_back", "prone", "airway"):
        parts = {k: _score(d, rule, temp) for k, d in (("photo", V[V.source != video_source]), ("video", V[V.source == video_source]))}
        for lv in LEVELS:
            r = dict(rule=rule, level=lv)
            for k, (s, bad) in parts.items():
                hit = s >= lv
                r.update({f"{k}_caught": int((hit & bad).sum()), f"{k}_unsafe": int(bad.sum()),
                          f"{k}_false": int((hit & ~bad).sum()), f"{k}_safe": int((~bad).sum())})
            rows.append(r)
    return pd.DataFrame(rows)


def choose(S, keep=0.90):
    """Fixed rule: the HIGHEST level that still catches at least `keep` of the unsafe frames, in the photos AND in the video.
    (A higher level means fewer false alarms.) If no level manages it, the lowest level is used and marked."""
    out = {}
    for rule, d in S.groupby("rule", sort=False):
        ok = (d.photo_caught >= keep * d.photo_unsafe) & (d.video_caught >= keep * d.video_unsafe)
        out[rule] = dict(on=float(d[ok].level.max()) if ok.any() else float(d.level.min()), reached=bool(ok.any()))
    return out


def show(S, chosen):
    f = lambda a, b: f"{a}/{b}"
    for rule, d in S.groupby("rule", sort=False):
        t = pd.DataFrame({"level": d.level, "photos caught": list(map(f, d.photo_caught, d.photo_unsafe)),
                          "photos false alarms": list(map(f, d.photo_false, d.photo_safe)),
                          "video caught": list(map(f, d.video_caught, d.video_unsafe)),
                          "video false alarms": list(map(f, d.video_false, d.video_safe)),
                          "": ["<-- chosen" if abs(l - chosen[rule]["on"]) < 1e-6 else "" for l in d.level]})
        print(f"\n{TITLE[rule]}" + ("" if chosen[rule]["reached"] else "   (no level reached the target!)"))
        print(t.to_string(index=False))


def save(bundle, chosen, rule):
    """Writes the levels into bundle.json. The first version is kept as bundle_before_levels.json."""
    if rule not in ("not_on_back", "prone"):
        raise ValueError(rule)
    b = Path(bundle)
    if not (b / "bundle_before_levels.json").exists():
        shutil.copy(b / "bundle.json", b / "bundle_before_levels.json")
    m = json.loads((b / "bundle.json").read_text())
    on = {k: v["on"] for k, v in chosen.items()}
    m["alert_config"].update(prone_on=on["prone"], prone_off=on["prone"], airway_on=on["airway"], airway_off=on["airway"])
    m["not_on_back"] = dict(on=on["not_on_back"], off=on["not_on_back"])
    m["position_alarm"] = rule
    m["head_up"] = "the crop must be turned so that the baby's head is at the top (sleepsafe.alarm.load does this)"
    m["notes"] = "alarm levels chosen on validation photos and one validation home; not proven on other homes"
    (b / "bundle.json").write_text(json.dumps(m, indent=2))
    return m


class SleepAlarm(AlertState):
    """Same timers and smoothing as AlertState, but the position alarm can mean 'not on back'."""

    def __init__(self, cfg, rule="prone", on=None, off=None):
        super().__init__(cfg)
        self.rule, self.on, self.off = rule, on, off

    def score(self):
        if self.ema_posture is None:
            return None
        return float(1 - self.ema_posture[SUPINE_ID]) if self.rule == "not_on_back" else float(self.ema_posture[PRONE_ID])

    def _gate(self, kind, cond_on, cond_off, t):
        if kind == "prone" and self.rule == "not_on_back":
            s = self.score()
            cond_on, cond_off = s >= self.on, s <= self.off
        return super()._gate(kind, cond_on, cond_off, t)

    def update(self, t, p_posture=None, p_airway=None):
        r = super().update(t, p_posture, p_airway)
        r["position_score"] = self.score()
        r["ringing"] = [TITLE[self.rule if k == "prone" else k] for k, v in r["alarms"].items() if v]
        return r


VIEWS = ("whole baby", "close-up of the face")
FACE_PART = 0.6      # the face is looked for in the top-centre 60% of the head-up square


class HeadUp:
    """Turns the picture head-up and gives each task the crop it was trained on:
    position <- the whole baby;  face <- only the head part (top-centre of the head-up picture).
    For a close-up of the face the whole picture is used for both."""

    def __init__(self, base, turn, view="whole baby"):
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.base, self.turn, self.size, self.view = base, int(turn) % 4, base.size, view

    def _square(self, frame_rgb, roi, size):
        from .imgops import roi_crop
        H, W = frame_rgb.shape[:2]
        return np.rot90(roi_crop(frame_rgb, roi or (0, 0, W, H), size), self.turn).copy()

    def patch(self, frame_rgb, roi=None):
        return self._square(frame_rgb, roi, self.size)

    def face_patch(self, frame_rgb, roi=None):
        if self.view != "whole baby":
            return self.patch(frame_rgb, roi)
        big = self._square(frame_rgb, roi, int(round(self.size / FACE_PART)))
        x = (big.shape[1] - self.size) // 2
        return big[:self.size, x:x + self.size].copy()

    def predict(self, frame_rgb, roi=None):
        position, face = self.base.predict_patch(self.patch(frame_rgb, roi))
        if self.view == "whole baby":
            face = self.base.predict_patch(self.face_patch(frame_rgb, roi))[1]
        return position, face


def load(bundle, head_points="up", view="whole baby"):
    """-> (predictor, function that makes a fresh alarm, bundle settings)"""
    b = Path(bundle)
    m = json.loads((b / "bundle.json").read_text())
    if "position_alarm" not in m:
        raise RuntimeError("This bundle has no alarm levels yet: run notebook 08, cells 1 to 4, first")
    # An alarm stops when the score has stayed below its own level for hold_off_s seconds. (Lower stop levels, as used before
    # 30 Dec 03:40, could leave the alarm ringing for ever on a safe baby. The timers already prevent flicker.)
    m["alert_config"].update(prone_off=m["alert_config"]["prone_on"], airway_off=m["alert_config"]["airway_on"])
    m["not_on_back"]["off"] = m["not_on_back"]["on"]
    base = OnnxPredictor(b / m["onnx"], m["input_size"], m["temperature"]["posture"], m["temperature"]["airway"])
    new = lambda: SleepAlarm(AlertConfig(**m["alert_config"]), m["position_alarm"], **m["not_on_back"])
    return HeadUp(base, TURNS[head_points], view), new, m


def check_face_crop(bundle, M, std_root, split="val", source="air400"):
    """Validation monitor frames, treated like a live camera: a square around the whole baby, no head box given.
    Compares the face alarm on the whole-baby crop with the one on the automatic head part."""
    if split != "val":
        raise ValueError("validation only")
    from .imgops import EXPAND
    pred, _, m = load(bundle)
    D = M[(M.source == source) & (M.split == split)]
    lab = D[(D.kind == "head") & (D.airway >= 0)].drop_duplicates("orig_name").set_index("orig_name").airway
    S = []
    for r in D[D.kind == "body"].drop_duplicates("orig_name").itertuples():
        if r.orig_name in lab.index:
            im, h = cv2.imread(str(Path(std_root) / r.std_path))[:, :, ::-1], max(r.w, r.h) * EXPAND["body"]["eval"] / 2
            cx, cy = r.x + r.w / 2, r.y + r.h / 2
            roi = (cx - h, cy - h, cx + h, cy + h)
            S.append((lab[r.orig_name] != CLEAR_ID, *(1 - pred.base.predict_patch(f(im, roi))[1][CLEAR_ID] for f in (pred.patch, pred.face_patch))))
    S, lv = np.array(S, float), m["alert_config"]["airway_on"]
    bad = S[:, 0] == 1
    return pd.DataFrame([dict(face_from=n, level=lv, covered_caught=f"{int((S[bad, i] >= lv).sum())}/{int(bad.sum())}",
                              false_alarms=f"{int((S[~bad, i] >= lv).sum())}/{int((~bad).sum())}") for i, n in ((1, "whole baby (before)"), (2, "head part (now)"))])


def run(path, pred, alarm, roi=None, fps=2.0, out=None):
    """Whole video -> (table with one row per sampled frame, list of alarms). `out` = optional annotated video."""
    rows, wr, t = [], None, 0.0
    for t, fr in iter_frames(path, fps):
        r = alarm.update(t, *(pred.predict(fr, roi=roi) if fr is not None else (None, None)))
        rows.append(r)
        if out is not None and fr is not None:
            if wr is None:
                wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fr.shape[1], fr.shape[0]))
            im, k = fr[:, :, ::-1].copy(), max(0.5, fr.shape[1] / 1100)
            col = (0, 0, 255) if r["ringing"] else (0, 160, 0)
            for i, s in enumerate([f"{t:.0f}s  {r['posture']} / face {r['airway']}"] + (["ALARM: " + ", ".join(r["ringing"])] if r["ringing"] else [])):
                y = int((i + 1) * 32 * k)
                th = max(1, int(2 * k))
                (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, k, th)
                cv2.rectangle(im, (0, y - int(26 * k)), (20 + tw, y + int(8 * k)), (255, 255, 255), -1)
                cv2.putText(im, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, k, col, th, cv2.LINE_AA)
            if roi is not None:
                cv2.rectangle(im, tuple(map(int, roi[:2])), tuple(map(int, roi[2:])), (255, 200, 0), 2)
            wr.write(im)
    if wr is not None:
        wr.release()
    if not rows:
        raise IOError("no frames could be read from this video")
    ev = [(TITLE[alarm.rule if k == "prone" else k], round(s, 1), round(e, 1)) for k, s, e in alarm.close(t)]
    return pd.DataFrame(rows), ev
