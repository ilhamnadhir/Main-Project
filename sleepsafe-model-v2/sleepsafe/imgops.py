"""Cropping, augmentation and synthetic occlusion. numpy/OpenCV only (no torch) and used
IDENTICALLY by training, evaluation, ONNX/edge inference and the video demo."""
import cv2
import numpy as np

from .schema import AIRWAY_ID

PAD_VALUE = 114  # letterbox grey

# crop-expansion policy: side = max(box_w, box_h) * expand
EXPAND = {
    "body": dict(train=(1.0, 2.2), eval=1.3, robust=(1.0, 1.3, 1.8, 2.5)),
    "head": dict(train=(1.3, 4.0), eval=2.0, robust=(1.3, 2.0, 3.0, 4.0)),
}


def crop_square(img, cx, cy, side):
    """side x side patch centred on (cx,cy); outside the image is padded grey (letterbox)."""
    H, W = img.shape[:2]
    side = int(round(min(max(side, 8), 2 * max(H, W))))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    patch = np.full((side, side, 3), PAD_VALUE, np.uint8)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return patch, (x0, y0, side)


def resize_square(patch, out):
    interp = cv2.INTER_AREA if patch.shape[0] > out else cv2.INTER_LINEAR
    return cv2.resize(patch, (out, out), interpolation=interp)


def crop_resize(img, cx, cy, side, out):
    """THE one crop+resize used everywhere (train/eval/edge/cloud)."""
    p, meta = crop_square(img, cx, cy, side)
    return resize_square(p, out), meta


def box_crop(img, box, expand, out, jitter=0.0, rng=None):
    """box=(x,y,w,h) in image pixels. jitter = max centre shift as a fraction of the crop side."""
    x, y, w, h = box
    cx, cy, side = x + w / 2, y + h / 2, max(w, h) * expand
    if jitter and rng is not None:
        cx += rng.uniform(-jitter, jitter) * side
        cy += rng.uniform(-jitter, jitter) * side
    return crop_resize(img, cx, cy, side, out)


def roi_crop(img, roi, out):
    """Fixed camera ROI (x0,y0,x1,y1) -> letterboxed square. Use this at deployment when no detector is used."""
    x0, y0, x1, y1 = roi
    return crop_resize(img, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), out)[0]


def to_patch_coords(box, meta, out):
    """image-space (x,y,w,h) -> coordinates inside the resized patch."""
    x0, y0, side = meta
    s = out / float(side)
    return ((box[0] - x0) * s, (box[1] - y0) * s, box[2] * s, box[3] * s)


# --------------------------------------------------------------------------- augmentation
_LEVELS = {  # rotation deg, p_gray, brightness(alpha,beta), p_blur, p_noise, p_jpeg
    "none": None,
    "light": dict(rot=8, gray=0.15, a=0.25, b=25, blur=0.15, noise=0.15, jpeg=0.25),
    "medium": dict(rot=15, gray=0.30, a=0.40, b=40, blur=0.25, noise=0.25, jpeg=0.40),
}


def to_gray3(p):
    g = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[:, :, None], 3, axis=2)


def ir_like(p, rng):
    """Cheap night-vision look: grey, gamma, mild noise."""
    g = to_gray3(p).astype(np.float32) / 255.0
    g = np.power(g, rng.uniform(0.7, 1.5)) * rng.uniform(0.8, 1.2)
    g += rng.normal(0, rng.uniform(0.0, 0.04), g.shape)
    return np.clip(g * 255, 0, 255).astype(np.uint8)


def augment(p, rng, level="light", flip=True):
    cfg = _LEVELS[level]
    if cfg is None:
        return p
    if flip and rng.random() < 0.5:
        p = p[:, ::-1]
    out = p.shape[0]
    if cfg["rot"] and rng.random() < 0.5:
        M = cv2.getRotationMatrix2D((out / 2, out / 2), rng.uniform(-cfg["rot"], cfg["rot"]), 1.0)
        p = cv2.warpAffine(np.ascontiguousarray(p), M, (out, out), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(PAD_VALUE,) * 3)
    p = np.ascontiguousarray(p)
    if rng.random() < cfg["gray"]:
        p = ir_like(p, rng)
    if rng.random() < 0.7:
        p = cv2.convertScaleAbs(p, alpha=1 + rng.uniform(-cfg["a"], cfg["a"]), beta=rng.uniform(-cfg["b"], cfg["b"]))
    if rng.random() < cfg["blur"]:
        k = int(rng.choice([3, 5]))
        p = cv2.GaussianBlur(p, (k, k), 0)
    if rng.random() < cfg["noise"]:
        p = np.clip(p.astype(np.float32) + rng.normal(0, rng.uniform(2, 8), p.shape), 0, 255).astype(np.uint8)
    if rng.random() < cfg["jpeg"]:  # cloud-streaming realism: frames arrive JPEG-compressed
        ok, enc = cv2.imencode(".jpg", p[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        if ok:
            p = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(p)


def degrade(p, kind):
    """Deterministic robustness-test transforms for evaluation: gray | dark | blur | jpeg | ir."""
    if kind == "gray":
        return to_gray3(p)
    if kind == "dark":
        return cv2.convertScaleAbs(p, alpha=0.45, beta=-10)
    if kind == "blur":
        return cv2.GaussianBlur(p, (7, 7), 0)
    if kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", p[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 25])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    if kind == "ir":
        return ir_like(p, np.random.default_rng(0))
    raise ValueError(kind)


# --------------------------------------------------------------------------- synthetic occlusion
_PALETTE = [(245, 245, 240), (250, 235, 215), (255, 220, 225), (200, 225, 245), (215, 215, 215),
            (255, 245, 190), (190, 215, 190), (150, 170, 210), (230, 190, 200), (120, 120, 130)]


def fabric_texture(h, w, rng):
    """Procedural 'blanket': colour + low-frequency folds + weave + grain."""
    base = np.array(_PALETTE[int(rng.integers(len(_PALETTE)))], np.float32)
    low = cv2.resize(rng.random((4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f1, f2 = rng.uniform(0.4, 1.2), rng.uniform(0.4, 1.2)
    weave = 0.5 * (np.sin(xx * f1) + np.sin(yy * f2))
    ang = rng.uniform(0, np.pi)
    fold = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) / rng.uniform(6, 20))
    shade = 1 + 0.18 * (low - 0.5) + 0.02 * weave + 0.05 * fold
    tex = base[None, None, :] * shade[:, :, None] + rng.normal(0, 2.0, (h, w, 3))
    return np.clip(tex, 0, 255).astype(np.uint8)


def _blob_mask(h, w, cover_boxes, rng, grow=(1.1, 1.8)):
    """Rotated ellipse covering all cover_boxes (x,y,w,h)."""
    xs = [b[0] for b in cover_boxes] + [b[0] + b[2] for b in cover_boxes]
    ys = [b[1] for b in cover_boxes] + [b[1] + b[3] for b in cover_boxes]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    ax = max(max(xs) - min(xs), 6) / 2 * rng.uniform(*grow) * 1.2
    ay = max(max(ys) - min(ys), 6) / 2 * rng.uniform(*grow) * 1.2
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), float(rng.uniform(0, 180)), 0, 360, 255, -1)
    return m


def _composite(img, mask_hard, rng):
    h, w = mask_hard.shape
    tex = fabric_texture(h, w, rng)
    sig = float(rng.uniform(1.5, 4.0))
    soft = cv2.GaussianBlur(mask_hard, (0, 0), sig).astype(np.float32)[:, :, None] / 255.0
    shadow = cv2.GaussianBlur(mask_hard, (0, 0), sig * 4).astype(np.float32)[:, :, None] / 255.0
    out = img.astype(np.float32) * (1 - 0.18 * shadow * (1 - soft))
    out = out * (1 - soft) + tex.astype(np.float32) * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def synth_blanket(patch, nose_box, mouth_box, rng, decoy_boxes=()):
    """Paste a fake blanket over nose and/or mouth of an (already 'clear') face crop.
    Boxes are (x,y,w,h) in patch pixels. Returns (new_patch, new_airway_id). TRAINING-ONLY augmentation."""
    h, w = patch.shape[:2]
    mode = rng.choice(["both", "both", "nose", "mouth"])
    cover = {"both": [nose_box, mouth_box], "nose": [nose_box], "mouth": [mouth_box]}[str(mode)]
    mask = _blob_mask(h, w, cover, rng)

    def covered(b):
        x, y, bw, bh = [int(round(v)) for v in b]
        x, y = max(x, 0), max(y, 0)
        reg = mask[y:y + max(bh, 1), x:x + max(bw, 1)]
        return float(reg.mean() / 255.0) if reg.size else 0.0

    nose_vis, mouth_vis = covered(nose_box) < 0.5, covered(mouth_box) < 0.5
    lab = "clear" if (nose_vis and mouth_vis) else ("blocked" if (not nose_vis and not mouth_vis) else "partial")
    return _composite(patch, mask, rng), AIRWAY_ID[lab]


def synth_decoy(patch, avoid_boxes, rng):
    """Blanket-like patch placed AWAY from the nose/mouth so 'patch present' is not a shortcut. Label unchanged."""
    h, w = patch.shape[:2]
    for _ in range(10):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        ax, ay = rng.uniform(0.08, 0.25) * w, rng.uniform(0.08, 0.25) * h
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), float(rng.uniform(0, 180)), 0, 360, 255, -1)
        ok = True
        for (x, y, bw, bh) in avoid_boxes:
            x, y = max(int(x), 0), max(int(y), 0)
            reg = m[y:y + max(int(bh), 1), x:x + max(int(bw), 1)]
            if reg.size and reg.mean() > 0:
                ok = False
        if ok:
            return _composite(patch, m, rng)
    return patch
