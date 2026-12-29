"""Class definitions and the (explicit, fail-loudly) mapping from dataset class names."""
import re

POSTURE_CLASSES = ["supine", "prone", "side"]          # back / stomach / (left+right) side
AIRWAY_CLASSES = ["clear", "partial", "blocked"]       # nose+mouth visible / one of them / neither
IGNORE_INDEX = -100                                     # "this sample has no label for this task"
POSTURE_ID = {c: i for i, c in enumerate(POSTURE_CLASSES)}
AIRWAY_ID = {c: i for i, c in enumerate(AIRWAY_CLASSES)}
PRONE_ID = POSTURE_ID["prone"]
CLEAR_ID = AIRWAY_ID["clear"]


def norm_name(s: str) -> str:
    """'Baby Lying On Stomach' / 'baby_lying_on_stomach' -> 'baby-lying-on-stomach'."""
    return re.sub(r"[\s_]+", "-", str(s).strip().lower())


# ---- posture datasets (SabiCare, Home, ...) ---------------------------------------------
# Left/right side are merged into "side". 'suspine' is the (misspelt) class name used by the
# Home dataset on Roboflow. Anything not listed in MAP or IGNORE raises UnmappedCategory.
POSTURE_MAP = {
    "supine": "supine", "suspine": "supine", "baby-lying-on-back": "supine", "lying-on-back": "supine",
    "on-back": "supine", "back": "supine", "face-up": "supine",
    "prone": "prone", "baby-lying-on-stomach": "prone", "lying-on-stomach": "prone",
    "on-stomach": "prone", "stomach": "prone", "face-down": "prone",
    "sideways": "side", "side": "side", "lateral": "side", "lying-on-side": "side",
    "baby-lying-on-left-side": "side", "baby-lying-on-right-side": "side",
    "left-side": "side", "right-side": "side",
}
POSTURE_IGNORE = {
    "baby", "baby-crawling", "baby-lifted", "baby-sitting", "crawling", "lifted", "sitting",
    "objects", "object", "crib", "bed", "person", "adult", "blanket", "toy", "lay", "climbing",
}

# ---- face-part datasets (infant-pose-estimation) ----------------------------------------
FACE_MAP = {
    "head": "head", "face": "head", "baby-head": "head", "infant-head": "head",
    "nose": "nose", "mouth": "mouth", "lips": "mouth",
    "eye": "eye", "eyes": "eye", "left-eye": "eye", "right-eye": "eye",
}
FACE_IGNORE = {"ear", "ears", "hand", "hands", "body", "baby", "blanket", "chin", "cheek", "forehead"}


class UnmappedCategory(ValueError):
    """Raised when a dataset has a class name we have not explicitly mapped or ignored."""


def resolve_categories(names, role, extra_map=None, extra_ignore=None):
    """names: raw category names that actually occur in annotations.
    role: 'posture' or 'face'.  Returns {raw_name: target or None(ignored)}.
    Raises UnmappedCategory with a ready-to-paste fix if anything is unknown."""
    if role == "posture":
        mp, ig = dict(POSTURE_MAP), set(POSTURE_IGNORE)
    elif role == "face":
        mp, ig = dict(FACE_MAP), set(FACE_IGNORE)
    else:
        raise ValueError(f"role must be 'posture' or 'face', got {role!r}")
    mp.update({norm_name(k): v for k, v in (extra_map or {}).items()})
    ig |= {norm_name(x) for x in (extra_ignore or [])}
    out, unknown = {}, []
    for raw in names:
        n = norm_name(raw)
        if n in mp:
            out[raw] = mp[n]
        elif n in ig:
            out[raw] = None
        else:
            unknown.append(raw)
    if unknown:
        targets = "supine/prone/side" if role == "posture" else "head/nose/mouth/eye"
        lines = "\n".join(f'    "{u}": "<{targets}>",   # or add "{u}" to EXTRA_IGNORE' for u in unknown)
        raise UnmappedCategory(
            f"{len(unknown)} class name(s) are not mapped for role '{role}': {unknown}\n"
            f"Decide what each one means, then add to this dataset's EXTRA_MAP, e.g.\n{lines}")
    if role == "posture" and not any(v in POSTURE_CLASSES for v in out.values()):
        raise UnmappedCategory(f"None of {list(names)} maps to supine/prone/side - is this the right dataset/role?")
    return out
