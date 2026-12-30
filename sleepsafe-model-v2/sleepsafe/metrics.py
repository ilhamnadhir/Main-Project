"""Evaluation maths in plain numpy so it is testable anywhere. Inputs are class-index labels y,
predicted indices p, or probability matrices P (n x k)."""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(z, T=1.0):
    z = np.asarray(z, np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def confusion(y, p, k):
    cm = np.zeros((k, k), int)
    np.add.at(cm, (np.asarray(y), np.asarray(p)), 1)
    return cm  # rows = truth, cols = prediction


def prf(y, p, k):
    cm = confusion(y, p, k)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return prec, rec, f1, cm


def macro_f1(y, p, k):
    y = np.asarray(y)
    present = np.unique(y)
    _, _, f1, _ = prf(y, p, k)
    return float(f1[present].mean()) if len(y) else float("nan")


def accuracy(y, p):
    return float((np.asarray(y) == np.asarray(p)).mean()) if len(y) else float("nan")


def binary_alarm_stats(y_pos, alarm):
    """y_pos: truth is 'unsafe' (bool); alarm: system raised alarm (bool)."""
    y_pos, alarm = np.asarray(y_pos, bool), np.asarray(alarm, bool)
    tp, fn = int((y_pos & alarm).sum()), int((y_pos & ~alarm).sum())
    fp, tn = int((~y_pos & alarm).sum()), int((~y_pos & ~alarm).sum())
    return dict(recall=tp / max(tp + fn, 1), false_alarm_rate=fp / max(fp + tn, 1), precision=tp / max(tp + fp, 1),
                tp=tp, fn=fn, fp=fp, tn=tn)


def ece(P, y, bins=15):
    P, y = np.asarray(P), np.asarray(y)
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def nll(logits, y, T=1.0):
    P = softmax(logits, T)
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017): one scalar T>0 minimising NLL on the VALIDATION set."""
    res = minimize_scalar(lambda t: nll(logits, y, t), bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def cluster_bootstrap(metric_fn, y, p, groups, n=1000, seed=0, alpha=0.05):
    """95% CI resampling whole groups (frames from the same session/image move together)."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(ug))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        ix = np.concatenate([idx_by[i] for i in pick])
        v = metric_fn(y[ix], p[ix])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric_fn(y, p)), float(lo), float(hi)


def threshold_for_recall(score, is_pos, target=0.95):
    """Largest threshold t such that recall(score>=t) >= target on the given data (tune on VAL, report on TEST)."""
    score, is_pos = np.asarray(score, float), np.asarray(is_pos, bool)
    pos = np.sort(score[is_pos])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))  # how many positives we are allowed to miss
    t = pos[min(k, len(pos) - 1)]
    return float(t)


def operating_points(score, is_pos, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    rows = []
    for t in thresholds:
        s = binary_alarm_stats(is_pos, np.asarray(score) >= t)
        rows.append(dict(threshold=t, recall=round(s["recall"], 4), false_alarm_rate=round(s["false_alarm_rate"], 4),
                         precision=round(s["precision"], 4)))
    return rows


def coverage_accuracy(P, y, min_conf=0.7):
    P, y = np.asarray(P), np.asarray(y)
    m = P.max(1) >= min_conf
    return dict(coverage=float(m.mean()), accuracy_on_covered=float((P[m].argmax(1) == y[m]).mean()) if m.any() else float("nan"))
