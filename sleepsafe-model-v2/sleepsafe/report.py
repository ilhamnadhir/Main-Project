"""Turns raw per-sample logits (a DataFrame) into the numbers you put in a report. Torch-free.
pred_df columns: sample_id, source, group, kind, posture, airway, lp0..lp2 (posture logits), la0..la2 (airway logits)."""
import pandas as pd

from . import metrics as M
from .schema import AIRWAY_CLASSES, CLEAR_ID, POSTURE_CLASSES, PRONE_ID


def _logits(df, pre):
    return df[[f"{pre}{i}" for i in range(3)]].to_numpy(float)


def task_view(df, task):
    """rows that have a label for this task -> (y, logits, sub_df)."""
    col, pre = ("posture", "lp") if task == "posture" else ("airway", "la")
    sub = df[df[col] >= 0]
    return sub[col].to_numpy(int), _logits(sub, pre), sub


def fit_calibration(val_df):
    """Temperature per head, fitted on VALIDATION only."""
    cal = {}
    for task in ("posture", "airway"):
        y, lg, _ = task_view(val_df, task)
        cal[task] = M.fit_temperature(lg, y) if len(y) >= 30 else 1.0
    return cal


def choose_thresholds(val_df, cal, recall_target=0.95):
    """Operating points picked on VALIDATION: P(prone) and P(airway not clear) thresholds for the recall target."""
    th = {}
    y, lg, _ = task_view(val_df, "posture")
    if len(y):
        P = M.softmax(lg, cal["posture"])
        th["prone"] = M.threshold_for_recall(P[:, PRONE_ID], y == PRONE_ID, recall_target)
    y, lg, _ = task_view(val_df, "airway")
    if len(y):
        P = M.softmax(lg, cal["airway"])
        th["airway"] = M.threshold_for_recall(1 - P[:, CLEAR_ID], y != CLEAR_ID, recall_target)
    return th


def summarise(df, cal, thr, n_boot=500, seed=0, conf_min=0.7):
    """Everything for one split. Returns nested dict (JSON-serialisable)."""
    out = {}
    for task, names in (("posture", POSTURE_CLASSES), ("airway", AIRWAY_CLASSES)):
        y, lg, sub = task_view(df, task)
        if len(y) == 0:
            continue
        k = len(names)
        P0, P = M.softmax(lg), M.softmax(lg, cal[task])
        p = P.argmax(1)
        prec, rec, f1, cm = M.prf(y, p, k)
        f1_pt, lo, hi = M.cluster_bootstrap(lambda a, b: M.macro_f1(a, b, k), y, p, sub.group.to_numpy(), n=n_boot, seed=seed)
        acc, alo, ahi = M.cluster_bootstrap(M.accuracy, y, p, sub.group.to_numpy(), n=n_boot, seed=seed)
        t = dict(n=int(len(y)), accuracy=round(acc, 4), accuracy_ci=[round(alo, 4), round(ahi, 4)],
                 macro_f1=round(f1_pt, 4), macro_f1_ci=[round(lo, 4), round(hi, 4)],
                 per_class={names[i]: dict(precision=round(float(prec[i]), 4), recall=round(float(rec[i]), 4), f1=round(float(f1[i]), 4),
                                           support=int(cm[i].sum())) for i in range(k)},
                 confusion=cm.tolist(), ece_raw=round(M.ece(P0, y), 4), ece_calibrated=round(M.ece(P, y), 4),
                 temperature=round(cal[task], 3), coverage=M.coverage_accuracy(P, y, conf_min))
        # safety view
        if task == "posture":
            score, pos, key = P[:, PRONE_ID], y == PRONE_ID, "prone"
        else:
            score, pos, key = 1 - P[:, CLEAR_ID], y != CLEAR_ID, "airway"
        if key in thr:
            t["safety"] = dict(threshold=round(thr[key], 4), **{k_: (round(v, 4) if isinstance(v, float) else v)
                               for k_, v in M.binary_alarm_stats(pos, score >= thr[key]).items()})
        t["operating_points"] = M.operating_points(score, pos)
        if sub.source.nunique() > 1:
            t["per_source"] = {s: dict(n=int(len(g)), macro_f1=round(M.macro_f1(g[task].to_numpy(int),
                                       M.softmax(_logits(g, "lp" if task == "posture" else "la"), cal[task]).argmax(1), k), 4),
                                       accuracy=round(M.accuracy(g[task].to_numpy(int),
                                       M.softmax(_logits(g, "lp" if task == "posture" else "la"), cal[task]).argmax(1)), 4))
                               for s, g in sub.groupby("source")}
        out[task] = t
    return out


def flatten_for_table(summary):
    """One compact row per task for printing/comparing runs."""
    rows = []
    for task, t in summary.items():
        r = dict(task=task, n=t["n"], acc=t["accuracy"], macro_f1=t["macro_f1"], f1_lo=t["macro_f1_ci"][0], f1_hi=t["macro_f1_ci"][1],
                 ece=t["ece_calibrated"])
        if "safety" in t:
            r.update(unsafe_recall=t["safety"]["recall"], false_alarm=t["safety"]["false_alarm_rate"])
        rows.append(r)
    return pd.DataFrame(rows)


def robustness_table(summaries_by_condition):
    """{condition: summarise(...) output} -> DataFrame of macro-F1 per task per condition."""
    rows = []
    for cond, s in summaries_by_condition.items():
        row = {"condition": cond}
        for task, t in s.items():
            row[f"{task}_macroF1"] = t["macro_f1"]
            if "safety" in t:
                row[f"{task}_unsafe_recall"] = t["safety"]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def face_size_bins(df, std_sizes=None, bins=(0, 0.05, 0.12, 0.25, 1.01)):
    """Airway accuracy by how big the face is inside the crop (head box area / image area). Needs column 'head_frac'."""
    sub = df[df.airway >= 0].copy()
    if "head_frac" not in sub or sub.empty:
        return pd.DataFrame()
    sub["pred"] = sub[[f"la{i}" for i in range(3)]].to_numpy(float).argmax(1)
    sub["bin"] = pd.cut(sub.head_frac, bins=list(bins), include_lowest=True)
    return sub.groupby("bin", observed=True).apply(lambda g: pd.Series(dict(n=len(g), accuracy=float((g.pred == g.airway).mean()))),
                                                  include_groups=False)


def test_lock(run_dir, force=False, name="TEST_USED.json"):
    """The TEST split may be used for the headline numbers ONCE per run. Pick models with the validation split only.
    (This is the discipline that was missing when an overwritten checkpoint produced an unexplained first test result.)"""
    import json as _json
    import time as _time
    from pathlib import Path
    lock = Path(run_dir) / name
    if lock.exists() and not force:
        raise RuntimeError(f"{lock} exists: this run's test split was already evaluated on {_json.loads(lock.read_text())['when']}. "
                           "Re-using test for tuning inflates results. Train a NEW run, or pass force=True for diagnostics only.")
    lock.write_text(_json.dumps({"when": _time.strftime("%Y-%m-%d %H:%M:%S"), "forced": bool(force)}))


def model_card(run_name, cfg, summary, datasets, split_counts, extra_notes=()):
    """Markdown model card with the headline numbers and the honest limitations."""
    L = [f"# Model card - {run_name}", "", "## Intended use",
         "Research/prototype aid for a camera-based infant sleep-safety monitor (posture: supine/prone/side; airway visibility: clear/partial/blocked). "
         "NOT a medical device and NOT a replacement for safe-sleep practice or adult supervision.", "",
         "## Data", *[f"- {k}: {v}" for k, v in datasets.items()], "", f"Split sizes: {split_counts}", "",
         "## Training configuration", "```", str(cfg), "```", "", "## Results (held-out test split, 95% cluster-bootstrap CI)"]
    for task, t in summary.items():
        L += [f"### {task}", f"- n={t['n']}  accuracy={t['accuracy']} {t['accuracy_ci']}  macro-F1={t['macro_f1']} {t['macro_f1_ci']}",
              f"- calibration: ECE {t['ece_raw']} -> {t['ece_calibrated']} (T={t['temperature']})"]
        for c, v in t["per_class"].items():
            L.append(f"  - {c}: precision {v['precision']}  recall {v['recall']}  F1 {v['f1']}  (n={v['support']})")
        if "safety" in t:
            s = t["safety"]
            L.append(f"- safety operating point (threshold {s['threshold']} chosen on validation): recall of unsafe = {s['recall']}, "
                     f"false-alarm rate = {s['false_alarm_rate']}")
    L += ["", "## Known limitations", "- 'blocked' airway = camera cannot see nose/mouth (blanket, hand, face turned) - not proof of obstruction.",
          "- Airway labels in public data are partly DERIVED from which face parts annotators boxed; audit agreement is reported separately.",
          "- Public images are not your camera, cot, lighting or infants: only your own labelled test videos measure real performance.",
          "- Infants older than ~4-6 months roll by themselves; posture alone then says less about risk.", *[f"- {n}" for n in extra_notes]]
    return "\n".join(L)


def safety_ci(df, task, cal, thr, n=1000, seed=0):
    """Recall of the unsafe class and false-alarm rate at the chosen threshold, each with a 95% cluster-bootstrap CI."""
    y, lg, sub = task_view(df, task)
    P = M.softmax(lg, cal[task])
    if task == "posture":
        score, pos, key = P[:, PRONE_ID], (y == PRONE_ID), "prone"
    else:
        score, pos, key = 1 - P[:, CLEAR_ID], (y != CLEAR_ID), "airway"
    alarm = (score >= thr[key]).astype(int)
    pos = pos.astype(int)
    g = sub.group.to_numpy()

    def rec(a, b):
        return (a & b).sum() / a.sum() if a.sum() else float("nan")

    def far(a, b):
        neg = 1 - a
        return (neg & b).sum() / neg.sum() if neg.sum() else float("nan")
    return dict(recall=M.cluster_bootstrap(rec, pos, alarm, g, n=n, seed=seed),
                false_alarm=M.cluster_bootstrap(far, pos, alarm, g, n=n, seed=seed), n_pos=int(pos.sum()), n_neg=int((1 - pos).sum()))
